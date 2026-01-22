#!/usr/bin/env python3
"""
Satisfactory Production Optimizer
=================================
A linear programming optimizer for maximizing sink points in Satisfactory.

Decision Variables:
- x[r] = number of instances of recipe r running (continuous)
- s[r] = number of somersloops applied to recipe r (continuous)

Objective:
- Maximize total sink points per minute from net production

Constraints:
1. Material balance: net production >= 0 for all non-node items
2. Power balance: net power >= 0
3. Node constraints: node usage <= node availability
4. Somersloop constraints: 
   - s[r] <= somersloopSlots[r] * x[r] (can't use more sloops than slots)
   - sum(s[r]) <= total_somersloops (finite sloops available)
"""

import json
import argparse
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Set
from collections import defaultdict

try:
    from scipy.optimize import linprog, milp, Bounds, LinearConstraint
    import numpy as np
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

try:
    import pulp
    PULP_AVAILABLE = True
except ImportError:
    PULP_AVAILABLE = False


@dataclass
class Item:
    """Represents an item in the game."""
    id: str
    name: str
    sink_points: int
    form: str  # 'solid', 'liquid', 'gas', 'node'
    world_count: int  # For nodes: how many available; for others: 0


@dataclass
class Recipe:
    """Represents a recipe in the game."""
    id: str
    name: str
    duration: float  # seconds per cycle
    ingredients: List[Tuple[str, float]]  # [(item_id, amount), ...]
    products: List[Tuple[str, float]]  # [(item_id, amount), ...]
    power_usage: float  # MW (negative for power generation)
    somersloop_slots: int


@dataclass
class OptimizationResult:
    """Results from the optimization."""
    success: bool
    message: str
    total_sink_points_per_minute: float = 0.0
    recipe_usage: Dict[str, float] = field(default_factory=dict)  # recipe_id -> instances
    somersloop_usage: Dict[str, float] = field(default_factory=dict)  # recipe_id -> sloops used
    item_net_rates: Dict[str, float] = field(default_factory=dict)  # item_id -> net/min
    power_net: float = 0.0  # MW
    node_usage: Dict[str, float] = field(default_factory=dict)  # node_id -> usage
    overclock: float = 100.0  # Overclock percentage used


class SatisfactoryOptimizer:
    """Linear programming optimizer for Satisfactory production."""
    
    def __init__(self, recipes_file: str, items_file: str):
        self.items: Dict[str, Item] = {}
        self.recipes: Dict[str, Recipe] = {}
        self.nodes: Dict[str, int] = {}  # node_id -> availability
        
        self._load_items(items_file)
        self._load_recipes(recipes_file)
        
    def _load_items(self, filepath: str):
        """Load items from JSON file."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        for item_id, item_list in data.items():
            item_data = item_list[0]
            item = Item(
                id=item_id,
                name=item_data.get('name', item_id),
                sink_points=item_data.get('sinkPoints', 0),
                form=item_data.get('form', 'solid'),
                world_count=item_data.get('world', 0)
            )
            self.items[item_id] = item
            
            if item.form == 'node':
                self.nodes[item_id] = item.world_count
    
    def _load_recipes(self, filepath: str):
        """Load recipes from JSON file."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        # Track missing items
        missing_items = set()
        
        for recipe_id, recipe_list in data.items():
            recipe_data = recipe_list[0]
            
            ingredients = [
                (ing['item'], ing['amount'])
                for ing in recipe_data.get('ingredients', [])
            ]
            products = [
                (prod['item'], prod['amount'])
                for prod in recipe_data.get('products', [])
            ]
            
            # Check for missing items and add placeholder
            for item_id, _ in ingredients + products:
                if item_id not in self.items:
                    missing_items.add(item_id)
                    # Add placeholder item with 0 sink points
                    self.items[item_id] = Item(
                        id=item_id,
                        name=item_id,
                        sink_points=0,
                        form='solid',
                        world_count=0
                    )
            
            recipe = Recipe(
                id=recipe_id,
                name=recipe_data.get('name', recipe_id),
                duration=recipe_data.get('duration', 1.0),
                ingredients=ingredients,
                products=products,
                power_usage=recipe_data.get('powerUsage', 0),
                somersloop_slots=recipe_data.get('somersloopSlots', 0)
            )
            self.recipes[recipe_id] = recipe
        
        if missing_items:
            print(f"Warning: {len(missing_items)} items in recipes not found in items.json: {missing_items}")
            print("These items will have 0 sink points.")
    
    def get_rate_per_minute(self, amount: float, duration: float) -> float:
        """Calculate rate per minute from amount per cycle and cycle duration."""
        return (amount / duration) * 60.0
    
    def get_node_usage_per_instance(self, recipe: Recipe, node_id: str) -> float:
        """Calculate continuous node usage per recipe instance."""
        for ing_id, amount in recipe.ingredients:
            if ing_id == node_id:
                return amount / recipe.duration
        return 0.0
    
    def get_info(self) -> str:
        """Return a summary of the loaded data."""
        lines = []
        lines.append(f"Items: {len(self.items)}")
        lines.append(f"  - Nodes: {len(self.nodes)}")
        lines.append(f"  - Non-nodes: {len(self.items) - len(self.nodes)}")
        lines.append(f"Recipes: {len(self.recipes)}")
        
        sloopable = [r for r in self.recipes.values() if r.somersloop_slots > 0]
        lines.append(f"  - Sloopable: {len(sloopable)}")
        
        power_gen = [r for r in self.recipes.values() if r.power_usage < 0]
        lines.append(f"  - Power generating: {len(power_gen)}")
        
        return "\n".join(lines)
    
    def _build_pulp_model(
        self,
        total_somersloops: int,
        excluded_recipes: Optional[Set[str]] = None,
        excluded_items: Optional[Set[str]] = None,
        max_recipe_instances: Optional[Dict[str, float]] = None,
        min_production: Optional[Dict[str, float]] = None,
        max_production: Optional[Dict[str, float]] = None,
        overclock: float = 100.0,
        zero_sink_zero_production: bool = True
    ) -> Tuple['pulp.LpProblem', Dict, Dict]:
        """Build the PuLP LP model."""
        import math
        
        excluded_recipes = excluded_recipes or set()
        excluded_items = excluded_items or set()
        max_recipe_instances = max_recipe_instances or {}
        min_production = min_production or {}
        max_production = max_production or {}
        
        # Validate overclock
        if overclock < 1 or overclock > 250:
            raise ValueError(f"overclock must be between 1 and 250, got {overclock}")
        
        # Calculate overclock power multiplier: (overclock/100)^(log(2.5)/log(2))
        overclock_ratio = overclock / 100.0
        overclock_power_exponent = math.log(2.5) / math.log(2)  # ~1.3219
        overclock_power_mult = overclock_ratio ** overclock_power_exponent
        
        # Filter recipes
        active_recipes = {
            r_id: r for r_id, r in self.recipes.items()
            if r_id not in excluded_recipes
        }
        
        # Identify node extraction recipes (recipes that consume nodes)
        node_extraction_recipes = set()
        for r_id, recipe in active_recipes.items():
            for item_id, _ in recipe.ingredients:
                if item_id in self.nodes:
                    node_extraction_recipes.add(r_id)
                    break
        
        # Create problem
        prob = pulp.LpProblem("Satisfactory_Sink_Maximization", pulp.LpMaximize)
        
        # Decision variables
        # x[r] = number of instances of recipe r
        x = {}
        for r_id in active_recipes:
            upper = max_recipe_instances.get(r_id, None)
            x[r_id] = pulp.LpVariable(f"x_{r_id}", lowBound=0, upBound=upper)
        
        # s[r] = somersloops applied to recipe r (for sloopable recipes)
        s = {}
        for r_id, recipe in active_recipes.items():
            if recipe.somersloop_slots > 0:
                s[r_id] = pulp.LpVariable(f"s_{r_id}", lowBound=0)
        
        # Precompute item coefficients for recipes
        # For each item, compute the net production rate per recipe instance
        # and per somersloop
        item_coeffs_base = defaultdict(dict)  # item_id -> {recipe_id -> rate}
        item_coeffs_sloop = defaultdict(dict)  # item_id -> {recipe_id -> rate}
        
        for r_id, recipe in active_recipes.items():
            rate_mult = 60.0 / recipe.duration
            
            # Products add to item
            for item_id, amount in recipe.products:
                item_coeffs_base[item_id][r_id] = item_coeffs_base[item_id].get(r_id, 0) + amount * rate_mult
                
                # Somersloop boost for products
                if recipe.somersloop_slots > 0:
                    boost = 1.0 / recipe.somersloop_slots
                    item_coeffs_sloop[item_id][r_id] = item_coeffs_sloop[item_id].get(r_id, 0) + amount * rate_mult * boost
            
            # Ingredients subtract from item
            for item_id, amount in recipe.ingredients:
                item_coeffs_base[item_id][r_id] = item_coeffs_base[item_id].get(r_id, 0) - amount * rate_mult
        
        # Power coefficients (positive = production, negative = consumption)
        # For node extraction recipes, apply overclock power multiplier
        # For somersloops, add 3x additional power per somersloop (total 4x for slooped portion)
        power_coeffs_base = {}  # recipe_id -> power coefficient for x[r]
        power_coeffs_sloop = {}  # recipe_id -> power coefficient for s[r]
        
        for r_id, recipe in active_recipes.items():
            base_power = recipe.power_usage
            
            # Apply overclock power multiplier for node extraction recipes
            if r_id in node_extraction_recipes:
                effective_power = base_power * overclock_power_mult
            else:
                effective_power = base_power
            
            # Base power coefficient (negative of usage = positive for production)
            power_coeffs_base[r_id] = -effective_power
            
            # Somersloop power coefficient: 3x extra power per somersloop
            # (since slooped production uses 4x power, the extra is 3x per sloop)
            if recipe.somersloop_slots > 0:
                # Extra power per somersloop = 3 * base_power / slots
                # This makes fully slooped machine use 4x power
                extra_power_per_sloop = 3.0 * effective_power / recipe.somersloop_slots
                power_coeffs_sloop[r_id] = -extra_power_per_sloop
        
        # Objective: maximize sink points
        # Only count non-node items
        obj_terms = []
        for item_id, item in self.items.items():
            if item.form == 'node' or item_id in excluded_items:
                continue
            
            sink_pts = item.sink_points
            if sink_pts == 0:
                continue
            
            # Add terms for base production
            for r_id, rate in item_coeffs_base[item_id].items():
                obj_terms.append(sink_pts * rate * x[r_id])
            
            # Add terms for somersloop production
            for r_id, rate in item_coeffs_sloop[item_id].items():
                if r_id in s:
                    obj_terms.append(sink_pts * rate * s[r_id])
        
        prob += pulp.lpSum(obj_terms), "Total_Sink_Points"
        
        # Constraints
        
        # 1. Material balance for non-node items: net production >= 0
        all_items_in_recipes = set()
        for recipe in active_recipes.values():
            for item_id, _ in recipe.ingredients:
                all_items_in_recipes.add(item_id)
            for item_id, _ in recipe.products:
                all_items_in_recipes.add(item_id)
        
        for item_id in all_items_in_recipes:
            if item_id in self.nodes or item_id in excluded_items:
                continue
            
            # Net production = sum of (base + sloop) production
            terms = []
            for r_id, rate in item_coeffs_base[item_id].items():
                terms.append(rate * x[r_id])
            for r_id, rate in item_coeffs_sloop[item_id].items():
                if r_id in s:
                    terms.append(rate * s[r_id])
            
            if terms:
                # Check if this item has 0 sink points
                item = self.items.get(item_id)
                if zero_sink_zero_production and item and item.sink_points == 0:
                    # Force exactly zero net production for unsinkable items
                    prob += pulp.lpSum(terms) == 0, f"ZeroSink_{item_id}"
                else:
                    prob += pulp.lpSum(terms) >= 0, f"Balance_{item_id}"
        
        # 1b. Minimum production constraints (user-specified)
        for item_id, min_rate in min_production.items():
            if item_id in self.nodes:
                continue
            
            terms = []
            for r_id, rate in item_coeffs_base.get(item_id, {}).items():
                terms.append(rate * x[r_id])
            for r_id, rate in item_coeffs_sloop.get(item_id, {}).items():
                if r_id in s:
                    terms.append(rate * s[r_id])
            
            if terms:
                prob += pulp.lpSum(terms) >= min_rate, f"MinProd_{item_id}"
            elif min_rate > 0:
                # No recipes produce this item but minimum is required
                raise ValueError(f"Cannot satisfy min_production for {item_id}: no recipes produce it")
        
        # 1c. Maximum production constraints (user-specified)
        for item_id, max_rate in max_production.items():
            if item_id in self.nodes:
                continue
            
            terms = []
            for r_id, rate in item_coeffs_base.get(item_id, {}).items():
                terms.append(rate * x[r_id])
            for r_id, rate in item_coeffs_sloop.get(item_id, {}).items():
                if r_id in s:
                    terms.append(rate * s[r_id])
            
            if terms:
                prob += pulp.lpSum(terms) <= max_rate, f"MaxProd_{item_id}"
        
        # 2. Power balance: net power >= 0
        power_terms = []
        for r_id, coeff in power_coeffs_base.items():
            power_terms.append(coeff * x[r_id])
        for r_id, coeff in power_coeffs_sloop.items():
            if r_id in s:
                power_terms.append(coeff * s[r_id])
        if power_terms:
            prob += pulp.lpSum(power_terms) >= 0, "Power_Balance"
        
        # 3. Node constraints: usage <= availability * overclock_ratio
        for node_id, base_availability in self.nodes.items():
            # Scale availability by overclock (250% overclock = 2.5x availability)
            scaled_availability = base_availability * overclock_ratio
            
            terms = []
            for r_id, recipe in active_recipes.items():
                usage = self.get_node_usage_per_instance(recipe, node_id)
                if usage > 0:
                    terms.append(usage * x[r_id])
            
            if terms:
                # If availability is 0, the constraint enforces 0 usage
                prob += pulp.lpSum(terms) <= scaled_availability, f"Node_{node_id}"
        
        # 4. Somersloop linking: s[r] <= slots * x[r]
        for r_id, recipe in active_recipes.items():
            if recipe.somersloop_slots > 0:
                prob += s[r_id] <= recipe.somersloop_slots * x[r_id], f"Sloop_Link_{r_id}"
        
        # 5. Total somersloops constraint
        if total_somersloops is not None and s:
            prob += pulp.lpSum(s.values()) <= total_somersloops, "Total_Somersloops"
        
        return prob, x, s
    
    def optimize_pulp(
        self,
        total_somersloops: int = 100,
        excluded_recipes: Optional[Set[str]] = None,
        excluded_items: Optional[Set[str]] = None,
        max_recipe_instances: Optional[Dict[str, float]] = None,
        min_production: Optional[Dict[str, float]] = None,
        max_production: Optional[Dict[str, float]] = None,
        overclock: float = 100.0,
        zero_sink_zero_production: bool = True,
        solver: str = 'default',
        verbose: bool = False
    ) -> OptimizationResult:
        """
        Run optimization using PuLP.
        
        Args:
            total_somersloops: Total somersloops available (set to large number for unlimited)
            excluded_recipes: Recipe IDs to exclude from optimization
            excluded_items: Item IDs to exclude from balance constraints (treated as infinite)
            max_recipe_instances: Maximum instances for specific recipes
            min_production: Dict of {item_id: min_rate_per_minute} for minimum production constraints
            max_production: Dict of {item_id: max_rate_per_minute} for maximum production constraints
            overclock: Overclock percentage for node extractors (1-250, default 100)
            zero_sink_zero_production: If True, items with 0 sink points must have 0 net production
            solver: Solver to use ('default', 'highs', 'glpk', 'cbc')
            verbose: Print solver output
        
        Returns:
            OptimizationResult with solution details
        """
        if not PULP_AVAILABLE:
            return OptimizationResult(
                success=False,
                message="PuLP is not installed. Run: pip install pulp"
            )
        
        prob, x, s = self._build_pulp_model(
            total_somersloops=total_somersloops,
            excluded_recipes=excluded_recipes,
            excluded_items=excluded_items,
            max_recipe_instances=max_recipe_instances,
            min_production=min_production,
            max_production=max_production,
            overclock=overclock,
            zero_sink_zero_production=zero_sink_zero_production
        )
        
        # Select solver - use msg=0 for quiet, msg=1 for verbose
        msg_flag = 1 if verbose else 0
        if solver == 'highs':
            slv = pulp.HiGHS_CMD(msg=msg_flag)
        elif solver == 'glpk':
            slv = pulp.GLPK_CMD(msg=msg_flag)
        elif solver == 'cbc':
            slv = pulp.COIN_CMD(msg=msg_flag)
        else:
            # Default to CBC with message control
            slv = pulp.PULP_CBC_CMD(msg=msg_flag)
        
        # Solve
        prob.solve(slv)
        
        # Check result
        if prob.status != pulp.LpStatusOptimal:
            return OptimizationResult(
                success=False,
                message=f"Optimization failed: {pulp.LpStatus[prob.status]}"
            )
        
        # Extract results
        result = OptimizationResult(
            success=True,
            message="Optimal solution found",
            total_sink_points_per_minute=pulp.value(prob.objective)
        )
        
        # Recipe usage
        for r_id, var in x.items():
            val = var.varValue
            if val and val > 1e-6:
                result.recipe_usage[r_id] = val
        
        # Somersloop usage
        for r_id, var in s.items():
            val = var.varValue
            if val and val > 1e-6:
                result.somersloop_usage[r_id] = val
        
        # Calculate item net rates
        excluded_recipes = excluded_recipes or set()
        active_recipes = {r_id: r for r_id, r in self.recipes.items() if r_id not in excluded_recipes}
        
        for item_id in self.items:
            if self.items[item_id].form == 'node':
                continue
            
            net_rate = 0.0
            for r_id, recipe in active_recipes.items():
                if r_id not in result.recipe_usage:
                    continue
                
                instances = result.recipe_usage[r_id]
                rate_mult = 60.0 / recipe.duration
                
                # Base production
                for prod_id, amount in recipe.products:
                    if prod_id == item_id:
                        net_rate += amount * rate_mult * instances
                
                # Base consumption
                for ing_id, amount in recipe.ingredients:
                    if ing_id == item_id:
                        net_rate -= amount * rate_mult * instances
                
                # Somersloop boost
                if r_id in result.somersloop_usage:
                    sloops = result.somersloop_usage[r_id]
                    boost = 1.0 / recipe.somersloop_slots
                    for prod_id, amount in recipe.products:
                        if prod_id == item_id:
                            net_rate += amount * rate_mult * boost * sloops
            
            if abs(net_rate) > 1e-6:
                result.item_net_rates[item_id] = net_rate
        
        # Power - account for overclock on node extractors and somersloop power penalty
        import math
        overclock_ratio = overclock / 100.0
        overclock_power_exponent = math.log(2.5) / math.log(2)
        overclock_power_mult = overclock_ratio ** overclock_power_exponent
        
        # Identify node extraction recipes
        node_extraction_recipes = set()
        for r_id, recipe in self.recipes.items():
            for item_id, _ in recipe.ingredients:
                if item_id in self.nodes:
                    node_extraction_recipes.add(r_id)
                    break
        
        net_power = 0.0
        for r_id, instances in result.recipe_usage.items():
            recipe = self.recipes[r_id]
            base_power = recipe.power_usage
            
            # Apply overclock power multiplier for node extraction recipes
            if r_id in node_extraction_recipes:
                effective_power = base_power * overclock_power_mult
            else:
                effective_power = base_power
            
            # Base power consumption
            net_power -= effective_power * instances
            
            # Somersloop power penalty (3x extra per somersloop)
            if r_id in result.somersloop_usage and recipe.somersloop_slots > 0:
                sloops = result.somersloop_usage[r_id]
                extra_power_per_sloop = 3.0 * effective_power / recipe.somersloop_slots
                net_power -= extra_power_per_sloop * sloops
        
        result.power_net = net_power
        result.overclock = overclock
        
        # Node usage
        for node_id in self.nodes:
            usage = 0.0
            for r_id, instances in result.recipe_usage.items():
                recipe = self.recipes[r_id]
                usage += self.get_node_usage_per_instance(recipe, node_id) * instances
            if usage > 1e-6:
                result.node_usage[node_id] = usage
        
        return result
    
    def optimize(
        self,
        somersloops: int = 100,
        min_production: Optional[Dict[str, float]] = None,
        max_production: Optional[Dict[str, float]] = None,
        exclude_recipes: Optional[Set[str]] = None,
        exclude_items: Optional[Set[str]] = None,
        max_instances: Optional[Dict[str, float]] = None,
        overclock: float = 100.0,
        zero_sink_zero_production: bool = True,
        quiet: bool = True
    ) -> OptimizationResult:
        """
        Notebook-friendly optimization method with quiet output by default.
        
        Args:
            somersloops: Total somersloops available
            min_production: Dict of {item_id: min_rate_per_minute} for minimum production
            max_production: Dict of {item_id: max_rate_per_minute} for maximum production  
            exclude_recipes: Recipe IDs to exclude
            exclude_items: Item IDs to exclude from balance constraints
            max_instances: Maximum instances for specific recipes
            overclock: Overclock percentage for node extractors (1-250, default 100)
                       Scales node availability by overclock/100, and power by
                       (overclock/100)^1.3219 for extraction recipes
            zero_sink_zero_production: If True (default), items with 0 sink points
                                       must have exactly 0 net production
            quiet: Suppress solver output (default True for notebooks)
        
        Returns:
            OptimizationResult
        
        Example:
            >>> opt = SatisfactoryOptimizer('recipes.json', 'items.json')
            >>> result = opt.optimize(
            ...     somersloops=106,
            ...     overclock=250,  # Max overclock on all miners
            ...     min_production={'Desc_Computer_C': 10}
            ... )
            >>> print(f"Sink points: {result.total_sink_points_per_minute:,.0f}")
        """
        return self.optimize_pulp(
            total_somersloops=somersloops,
            excluded_recipes=exclude_recipes,
            excluded_items=exclude_items,
            max_recipe_instances=max_instances,
            min_production=min_production,
            max_production=max_production,
            overclock=overclock,
            zero_sink_zero_production=zero_sink_zero_production,
            verbose=not quiet
        )
    
    def find_item(self, search: str) -> List[Tuple[str, str]]:
        """
        Search for items by name (case-insensitive partial match).
        
        Returns:
            List of (item_id, item_name) tuples
        
        Example:
            >>> opt.find_item('computer')
            [('Desc_Computer_C', 'Computer'), ('Desc_ComputerSuper_C', 'Supercomputer')]
        """
        search_lower = search.lower()
        matches = []
        for item_id, item in self.items.items():
            if search_lower in item.name.lower() or search_lower in item_id.lower():
                matches.append((item_id, item.name))
        return sorted(matches, key=lambda x: x[1])
    
    def find_recipe(self, search: str) -> List[Tuple[str, str]]:
        """
        Search for recipes by name (case-insensitive partial match).
        
        Returns:
            List of (recipe_id, recipe_name) tuples
        """
        search_lower = search.lower()
        matches = []
        for recipe_id, recipe in self.recipes.items():
            if search_lower in recipe.name.lower() or search_lower in recipe_id.lower():
                matches.append((recipe_id, recipe.name))
        return sorted(matches, key=lambda x: x[1])
    
    def get_item_info(self, item_id: str) -> Optional[Dict]:
        """Get detailed info about an item."""
        item = self.items.get(item_id)
        if not item:
            return None
        
        # Find recipes that produce/consume this item
        produced_by = []
        consumed_by = []
        
        for r_id, recipe in self.recipes.items():
            rate_mult = 60.0 / recipe.duration
            
            for prod_id, amount in recipe.products:
                if prod_id == item_id:
                    produced_by.append({
                        'recipe_id': r_id,
                        'recipe_name': recipe.name,
                        'rate_per_min': amount * rate_mult,
                        'sloopable': recipe.somersloop_slots > 0
                    })
            
            for ing_id, amount in recipe.ingredients:
                if ing_id == item_id:
                    consumed_by.append({
                        'recipe_id': r_id,
                        'recipe_name': recipe.name,
                        'rate_per_min': amount * rate_mult
                    })
        
        return {
            'id': item.id,
            'name': item.name,
            'sink_points': item.sink_points,
            'form': item.form,
            'world_count': item.world_count,
            'produced_by': produced_by,
            'consumed_by': consumed_by
        }
    
    def get_recipe_info(self, recipe_id: str) -> Optional[Dict]:
        """Get detailed info about a recipe."""
        recipe = self.recipes.get(recipe_id)
        if not recipe:
            return None
        
        rate_mult = 60.0 / recipe.duration
        
        ingredients = []
        for item_id, amount in recipe.ingredients:
            item = self.items.get(item_id)
            ingredients.append({
                'item_id': item_id,
                'item_name': item.name if item else item_id,
                'amount_per_cycle': amount,
                'rate_per_min': amount * rate_mult
            })
        
        products = []
        for item_id, amount in recipe.products:
            item = self.items.get(item_id)
            products.append({
                'item_id': item_id,
                'item_name': item.name if item else item_id,
                'amount_per_cycle': amount,
                'rate_per_min': amount * rate_mult
            })
        
        return {
            'id': recipe.id,
            'name': recipe.name,
            'duration': recipe.duration,
            'power_usage': recipe.power_usage,
            'somersloop_slots': recipe.somersloop_slots,
            'ingredients': ingredients,
            'products': products
        }
    
    def format_result(self, result: OptimizationResult, top_n: int = 20) -> str:
        """Format optimization result for display."""
        lines = []
        
        if not result.success:
            lines.append(f"Optimization failed: {result.message}")
            return "\n".join(lines)
        
        lines.append("=" * 60)
        lines.append("OPTIMIZATION RESULT")
        lines.append("=" * 60)
        lines.append(f"\nTotal Sink Points per Minute: {result.total_sink_points_per_minute:,.2f}")
        lines.append(f"Net Power: {result.power_net:,.2f} MW")
        if result.overclock != 100.0:
            lines.append(f"Node Overclock: {result.overclock:.0f}%")
        
        # Top sink point items
        lines.append(f"\n--- TOP {top_n} ITEMS BY SINK CONTRIBUTION ---")
        item_contributions = []
        for item_id, rate in result.item_net_rates.items():
            if rate > 0:
                item = self.items.get(item_id)
                if item:
                    contribution = rate * item.sink_points
                    item_contributions.append((item_id, item.name, rate, item.sink_points, contribution))
        
        item_contributions.sort(key=lambda x: x[4], reverse=True)
        for item_id, name, rate, pts, contrib in item_contributions[:top_n]:
            lines.append(f"  {name}: {rate:,.2f}/min × {pts:,} = {contrib:,.2f} pts/min")
        
        # Somersloop usage
        total_sloops = sum(result.somersloop_usage.values())
        lines.append(f"\n--- SOMERSLOOP USAGE: {total_sloops:,.1f} total ---")
        sloop_sorted = sorted(result.somersloop_usage.items(), key=lambda x: x[1], reverse=True)
        for r_id, sloops in sloop_sorted[:top_n]:
            recipe = self.recipes.get(r_id)
            name = recipe.name if recipe else r_id
            lines.append(f"  {name}: {sloops:,.2f} somersloops")
        
        # Recipe usage
        lines.append(f"\n--- TOP {top_n} RECIPES BY USAGE ---")
        recipe_sorted = sorted(result.recipe_usage.items(), key=lambda x: x[1], reverse=True)
        for r_id, instances in recipe_sorted[:top_n]:
            recipe = self.recipes.get(r_id)
            name = recipe.name if recipe else r_id
            lines.append(f"  {name}: {instances:,.2f} instances")
        
        # Node usage - show scaled availability when overclocked
        overclock_ratio = result.overclock / 100.0
        lines.append(f"\n--- NODE USAGE ---")
        for node_id, usage in sorted(result.node_usage.items()):
            base_avail = self.nodes.get(node_id, 0)
            scaled_avail = base_avail * overclock_ratio
            name = self.items[node_id].name if node_id in self.items else node_id
            pct = (usage / scaled_avail * 100) if scaled_avail > 0 else 0
            if overclock_ratio != 1.0:
                lines.append(f"  {name}: {usage:,.2f} / {scaled_avail:.1f} ({pct:.1f}%) [base: {base_avail}]")
            else:
                lines.append(f"  {name}: {usage:,.2f} / {base_avail} ({pct:.1f}%)")
        
        return "\n".join(lines)
    
    def export_to_csv(self, result: OptimizationResult, filepath: str):
        """Export results to CSV files."""
        import csv
        
        # Recipe usage
        with open(f"{filepath}_recipes.csv", 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Recipe ID', 'Recipe Name', 'Instances', 'Somersloops'])
            for r_id, instances in sorted(result.recipe_usage.items(), key=lambda x: x[1], reverse=True):
                recipe = self.recipes.get(r_id)
                name = recipe.name if recipe else r_id
                sloops = result.somersloop_usage.get(r_id, 0)
                writer.writerow([r_id, name, instances, sloops])
        
        # Item rates
        with open(f"{filepath}_items.csv", 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Item ID', 'Item Name', 'Net Rate/min', 'Sink Points', 'Contribution/min'])
            for item_id, rate in sorted(result.item_net_rates.items(), key=lambda x: x[1], reverse=True):
                item = self.items.get(item_id)
                name = item.name if item else item_id
                pts = item.sink_points if item else 0
                contrib = rate * pts
                writer.writerow([item_id, name, rate, pts, contrib])
        
        # Node usage
        with open(f"{filepath}_nodes.csv", 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Node ID', 'Node Name', 'Usage', 'Available', 'Utilization %'])
            for node_id in sorted(self.nodes.keys()):
                usage = result.node_usage.get(node_id, 0)
                avail = self.nodes[node_id]
                name = self.items[node_id].name if node_id in self.items else node_id
                pct = (usage / avail * 100) if avail > 0 else 0
                writer.writerow([node_id, name, usage, avail, pct])
    
    def result_to_dataframes(self, result: OptimizationResult) -> Dict[str, 'pd.DataFrame']:
        """
        Convert optimization result to pandas DataFrames.
        
        Returns:
            Dict with keys 'recipes', 'items', 'nodes' containing DataFrames
        
        Example:
            >>> result = opt.optimize(somersloops=106)
            >>> dfs = opt.result_to_dataframes(result)
            >>> dfs['recipes'].head()
            >>> dfs['items'].sort_values('contribution', ascending=False).head(10)
        """
        try:
            import pandas as pd
        except ImportError:
            raise ImportError("pandas is required for result_to_dataframes(). Install with: pip install pandas")
        
        # Recipes DataFrame
        recipe_data = []
        for r_id, instances in result.recipe_usage.items():
            recipe = self.recipes.get(r_id)
            recipe_data.append({
                'recipe_id': r_id,
                'recipe_name': recipe.name if recipe else r_id,
                'instances': instances,
                'somersloops': result.somersloop_usage.get(r_id, 0),
                'power_per_instance': recipe.power_usage if recipe else 0,
                'total_power': recipe.power_usage * instances if recipe else 0
            })
        recipes_df = pd.DataFrame(recipe_data)
        if not recipes_df.empty:
            recipes_df = recipes_df.sort_values('instances', ascending=False)
        
        # Items DataFrame
        item_data = []
        for item_id, rate in result.item_net_rates.items():
            item = self.items.get(item_id)
            sink_pts = item.sink_points if item else 0
            item_data.append({
                'item_id': item_id,
                'item_name': item.name if item else item_id,
                'net_rate_per_min': rate,
                'sink_points': sink_pts,
                'contribution_per_min': rate * sink_pts
            })
        items_df = pd.DataFrame(item_data)
        if not items_df.empty:
            items_df = items_df.sort_values('contribution_per_min', ascending=False)
        
        # Nodes DataFrame
        node_data = []
        for node_id in self.nodes:
            usage = result.node_usage.get(node_id, 0)
            avail = self.nodes[node_id]
            node = self.items.get(node_id)
            node_data.append({
                'node_id': node_id,
                'node_name': node.name if node else node_id,
                'usage': usage,
                'available': avail,
                'utilization_pct': (usage / avail * 100) if avail > 0 else 0
            })
        nodes_df = pd.DataFrame(node_data)
        if not nodes_df.empty:
            nodes_df = nodes_df.sort_values('utilization_pct', ascending=False)
        
        return {
            'recipes': recipes_df,
            'items': items_df,
            'nodes': nodes_df,
            'summary': pd.DataFrame([{
                'total_sink_points_per_min': result.total_sink_points_per_minute,
                'net_power_mw': result.power_net,
                'total_somersloops_used': sum(result.somersloop_usage.values()),
                'recipes_used': len(result.recipe_usage)
            }])
        }
    
    def export_model_equations(self, filepath: str, excluded_recipes: Optional[Set[str]] = None):
        """
        Export the LP model equations in human-readable form.
        This helps understand what the optimizer is doing.
        """
        excluded_recipes = excluded_recipes or set()
        active_recipes = {r_id: r for r_id, r in self.recipes.items() if r_id not in excluded_recipes}
        
        with open(filepath, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("SATISFACTORY LP MODEL EQUATIONS\n")
            f.write("=" * 80 + "\n\n")
            
            # Decision Variables
            f.write("DECISION VARIABLES:\n")
            f.write("-" * 40 + "\n")
            f.write("x[r] = number of instances of recipe r running\n")
            f.write("s[r] = number of somersloops applied to recipe r (for sloopable recipes)\n\n")
            
            # Item balance equations
            f.write("ITEM BALANCE CONSTRAINTS (net production >= 0):\n")
            f.write("-" * 40 + "\n")
            
            # Build equations for each item
            item_equations = defaultdict(list)  # item_id -> [(coeff, var_name, recipe_name)]
            
            for r_id, recipe in active_recipes.items():
                rate_mult = 60.0 / recipe.duration
                
                # Products
                for item_id, amount in recipe.products:
                    if item_id in self.nodes:
                        continue
                    rate = amount * rate_mult
                    item_equations[item_id].append((rate, f"x_{r_id}", recipe.name))
                    
                    if recipe.somersloop_slots > 0:
                        boost = 1.0 / recipe.somersloop_slots
                        item_equations[item_id].append((rate * boost, f"s_{r_id}", f"{recipe.name} (sloop)"))
                
                # Ingredients
                for item_id, amount in recipe.ingredients:
                    if item_id in self.nodes:
                        continue
                    rate = -amount * rate_mult
                    item_equations[item_id].append((rate, f"x_{r_id}", recipe.name))
            
            for item_id in sorted(item_equations.keys()):
                item = self.items.get(item_id)
                item_name = item.name if item else item_id
                terms = item_equations[item_id]
                
                f.write(f"\n{item_name} ({item_id}):\n")
                for coeff, var, name in sorted(terms, key=lambda x: -abs(x[0])):
                    sign = "+" if coeff >= 0 else ""
                    f.write(f"  {sign}{coeff:,.2f}*{var}  # {name}\n")
                f.write(f"  >= 0\n")
            
            # Node constraints
            f.write("\n" + "=" * 40 + "\n")
            f.write("NODE CONSTRAINTS (usage <= availability):\n")
            f.write("-" * 40 + "\n")
            
            for node_id, availability in sorted(self.nodes.items()):
                node = self.items.get(node_id)
                node_name = node.name if node else node_id
                
                terms = []
                for r_id, recipe in active_recipes.items():
                    usage = self.get_node_usage_per_instance(recipe, node_id)
                    if usage > 0:
                        terms.append((usage, f"x_{r_id}", recipe.name))
                
                if terms:
                    f.write(f"\n{node_name} ({node_id}):\n")
                    for coeff, var, name in terms:
                        f.write(f"  +{coeff:,.2f}*{var}  # {name}\n")
                    f.write(f"  <= {availability}\n")
            
            # Power constraint
            f.write("\n" + "=" * 40 + "\n")
            f.write("POWER CONSTRAINT (net power >= 0):\n")
            f.write("-" * 40 + "\n")
            
            for r_id, recipe in sorted(active_recipes.items(), key=lambda x: -abs(x[1].power_usage)):
                power = -recipe.power_usage  # positive = production
                if abs(power) > 0.01:
                    sign = "+" if power >= 0 else ""
                    f.write(f"  {sign}{power:,.2f}*x_{r_id}  # {recipe.name}\n")
            f.write(f"  >= 0\n")
            
            # Somersloop constraints
            f.write("\n" + "=" * 40 + "\n")
            f.write("SOMERSLOOP CONSTRAINTS:\n")
            f.write("-" * 40 + "\n")
            f.write("\nLinking constraints (s[r] <= slots * x[r]):\n")
            
            for r_id, recipe in active_recipes.items():
                if recipe.somersloop_slots > 0:
                    f.write(f"  s_{r_id} <= {recipe.somersloop_slots}*x_{r_id}  # {recipe.name}\n")
            
            f.write("\nTotal somersloops: sum(s[r]) <= TOTAL_SOMERSLOOPS\n")
        
        return filepath
    
    def validate_solution(self, result: OptimizationResult, tolerance: float = 0.01) -> List[str]:
        """Validate that the solution satisfies all constraints."""
        issues = []
        
        # Check node constraints
        for node_id, availability in self.nodes.items():
            usage = result.node_usage.get(node_id, 0)
            if usage > availability + tolerance:
                issues.append(f"Node {node_id}: usage {usage:.2f} > availability {availability}")
        
        # Check material balance
        for item_id, net_rate in result.item_net_rates.items():
            if net_rate < -tolerance and item_id not in self.nodes:
                issues.append(f"Item {item_id}: negative net rate {net_rate:.4f}")
        
        # Check power
        if result.power_net < -tolerance:
            issues.append(f"Power: negative net power {result.power_net:.2f} MW")
        
        # Check somersloop linking
        for r_id, sloops in result.somersloop_usage.items():
            recipe = self.recipes.get(r_id)
            if recipe:
                instances = result.recipe_usage.get(r_id, 0)
                max_sloops = recipe.somersloop_slots * instances
                if sloops > max_sloops + tolerance:
                    issues.append(f"Recipe {r_id}: sloops {sloops:.2f} > max {max_sloops:.2f}")
        
        return issues


def main():
    parser = argparse.ArgumentParser(description='Satisfactory Production Optimizer')
    parser.add_argument('--recipes', '-r', default='recipes.json',
                        help='Path to recipes JSON file')
    parser.add_argument('--items', '-i', default='items.json',
                        help='Path to items JSON file')
    parser.add_argument('--somersloops', '-s', type=int, default=100,
                        help='Total somersloops available (default: 100)')
    parser.add_argument('--exclude-recipes', nargs='*', default=[],
                        help='Recipe IDs to exclude')
    parser.add_argument('--exclude-items', nargs='*', default=[],
                        help='Item IDs to exclude from balance constraints')
    parser.add_argument('--solver', choices=['default', 'highs', 'glpk', 'cbc'],
                        default='default', help='LP solver to use')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Verbose solver output')
    parser.add_argument('--export', '-e', default=None,
                        help='Export results to CSV with this prefix')
    parser.add_argument('--export-model', default=None,
                        help='Export LP model equations to this file')
    parser.add_argument('--validate', action='store_true',
                        help='Validate the solution')
    parser.add_argument('--info', action='store_true',
                        help='Print data info and exit')
    parser.add_argument('--top', type=int, default=20,
                        help='Number of top items/recipes to show (default: 20)')
    
    args = parser.parse_args()
    
    # Load optimizer
    optimizer = SatisfactoryOptimizer(args.recipes, args.items)
    
    if args.info:
        print(optimizer.get_info())
        return
    
    # Export model equations if requested
    if args.export_model:
        optimizer.export_model_equations(args.export_model, set(args.exclude_recipes))
        print(f"Model equations exported to {args.export_model}")
        if not args.export:  # If only exporting model, exit
            return
    
    # Run optimization
    result = optimizer.optimize_pulp(
        total_somersloops=args.somersloops,
        excluded_recipes=set(args.exclude_recipes),
        excluded_items=set(args.exclude_items),
        solver=args.solver,
        verbose=args.verbose
    )
    
    # Print results
    print(optimizer.format_result(result, top_n=args.top))
    
    # Validate if requested
    if args.validate:
        issues = optimizer.validate_solution(result)
        if issues:
            print("\n--- VALIDATION ISSUES ---")
            for issue in issues:
                print(f"  ⚠ {issue}")
        else:
            print("\n✓ Solution validated successfully")
    
    # Export if requested
    if args.export:
        optimizer.export_to_csv(result, args.export)
        print(f"\nResults exported to {args.export}_*.csv")


if __name__ == '__main__':
    main()