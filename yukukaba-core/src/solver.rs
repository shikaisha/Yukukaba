use crate::models::{Area, Card, Player};
use crate::scoring::{calculate_score, can_place_animal};
use std::collections::HashMap;

struct SolverState {
    pub areas: Vec<Area>,
    pub unplaced: Vec<Card>,
    pub animals: Vec<Card>,
    pub best_score: i32,
    pub best_placement: Vec<Vec<Card>>,
    pub best_unplaced: Vec<Card>,
    pub max_remaining_points: Vec<i32>,
    pub start_time: std::time::Instant,
    pub time_limit: std::time::Duration,
    pub timeout_reached: bool,
}

impl SolverState {
    fn solve(&mut self, depth: usize, prev_choice: usize) {
        if self.timeout_reached {
            return;
        }
        // Check timeout every 1024 iterations or so if needed, but depth based is fine
        // Using a counter could be faster, but Instant::elapsed() is quick enough
        if self.start_time.elapsed() >= self.time_limit {
            self.timeout_reached = true;
            return;
        }

        // Pruning: Branch and Bound
        if depth > 0 {
            let mut current_placed_points = 0;
            for a in &self.areas {
                let mut sum = 0;
                for animal in &a.placed_animals {
                    sum += crate::scoring::get_effective_point(animal, a);
                }
                current_placed_points += sum * a.card.area_odds;
            }
            let max_future = self.max_remaining_points[depth];
            let unplaced_penalty = (self.unplaced.len() as i32) * crate::scoring::PENALTY_PER_UNPLACED_ANIMAL;
            let ub = current_placed_points + max_future + unplaced_penalty;

            if ub <= self.best_score && self.best_score != i32::MIN {
                return;
            }
        }

        if depth == self.animals.len() {
            let park = crate::models::Park { areas: self.areas.clone() };
            let score = calculate_score(&park, &self.unplaced);
            if score > self.best_score {
                self.best_score = score;
                self.best_placement = self.areas.iter().map(|a| a.placed_animals.clone()).collect();
                self.best_unplaced = self.unplaced.clone();
            }
            return;
        }

        let is_identical_to_prev = depth > 0 && self.animals[depth].name == self.animals[depth - 1].name;
        let start_choice = if is_identical_to_prev { prev_choice } else { 0 };

        let num_areas = self.areas.len();

        for i in start_choice..num_areas {
            if self.timeout_reached { return; }
            let animal = self.animals[depth].clone();
            if can_place_animal(&animal, &self.areas[i]) {
                self.areas[i].placed_animals.push(animal);
                self.solve(depth + 1, i);
                self.areas[i].placed_animals.pop();
            }
        }

        if start_choice <= num_areas {
            if self.timeout_reached { return; }
            let animal = self.animals[depth].clone();
            self.unplaced.push(animal);
            self.solve(depth + 1, num_areas);
            self.unplaced.pop();
        }
    }
}

pub fn solve_placement(player: &Player) -> (Vec<Vec<Card>>, Vec<Card>) {
    let mut animals = player.animal_pool.clone();
    
    // Sort logic to optimize Branch and Bound:
    // Place higher base point and more restrictive (larger size) animals first.
    animals.sort_by(|a, b| {
        if a.name != b.name {
            b.base_point.cmp(&a.base_point)
                .then(b.base_size.cmp(&a.base_size))
                .then(a.name.cmp(&b.name))
        } else {
            std::cmp::Ordering::Equal
        }
    });

    let mut max_rem = vec![0; animals.len() + 1];
    let mut running_sum = 0;
    for (i, animal) in animals.iter().enumerate().rev() {
        // Assume maximum possible multiplier is 2, and max point boost is mostly base_point + 2
        // To be extremely safe, we take max possible single animal point x2. 
        // e.g., elephant is 5 -> 10, bear could be 4 -> 8.
        // A safe upper bound for single animal points is animal.base_point * 2 + 4.
        let max_val = (animal.base_point + 2) * 2;
        running_sum += max_val;
        max_rem[i] = running_sum;
    }

    let mut state = SolverState {
        areas: player.park.areas.clone(),
        unplaced: Vec::new(),
        animals,
        best_score: i32::MIN,
        best_placement: Vec::new(),
        best_unplaced: Vec::new(),
        max_remaining_points: max_rem,
        start_time: std::time::Instant::now(),
        time_limit: std::time::Duration::from_millis(5),
        timeout_reached: false,
    };

    for a in &mut state.areas {
        a.placed_animals.clear();
    }

    // 1. Greedy initialization to find a strong lower bound quickly
    // (A simple heuristic that places greedily)
    let mut greedy_areas = state.areas.clone();
    let mut greedy_unplaced = Vec::new();
    for animal in &state.animals {
        let mut best_idx = None;
        let mut best_gain = i32::MIN;
        
        for (i, area) in greedy_areas.iter().enumerate() {
            if can_place_animal(animal, area) {
                // Approximate gain
                let gain = crate::scoring::get_effective_point(animal, area) * area.card.area_odds;
                if gain > best_gain {
                    best_gain = gain;
                    best_idx = Some(i);
                }
            }
        }
        if let Some(i) = best_idx {
            greedy_areas[i].placed_animals.push(animal.clone());
        } else {
            greedy_unplaced.push(animal.clone());
        }
    }
    let greedy_park = crate::models::Park { areas: greedy_areas.clone() };
    let init_score = calculate_score(&greedy_park, &greedy_unplaced);
    state.best_score = init_score;
    state.best_placement = greedy_areas.into_iter().map(|a| a.placed_animals).collect();
    state.best_unplaced = greedy_unplaced;

    // 2. Exact DFS with Branch and Bound
    state.solve(0, 0);

    (state.best_placement, state.best_unplaced)
}
