import heapq
import random
import time

# Goal state of the 8-puzzle
GOAL_STATE = ((1, 2, 3),
              (8, 0, 4),
              (7, 6, 5))

# Possible moves (up, down, left, right)
MOVES = {'U': (-1, 0), 'D': (1, 0), 'L': (0, -1), 'R': (0, 1)}

def generate_random_state():
    """Generates a random solvable 8-puzzle initial state."""
    while True:
        numbers = list(range(9))
        random.shuffle(numbers)
        state = tuple(tuple(numbers[i*3:(i+1)*3]) for i in range(3))
        if is_solvable(state):
            return state

def is_solvable(state):
    """Checks if the given 8-puzzle state is solvable."""
    flat_state = sum(state, ())
    inversions = sum(
        flat_state[i] > flat_state[j] 
        for i in range(len(flat_state)) 
        for j in range(i + 1, len(flat_state)) 
        if flat_state[i] and flat_state[j]
    )
    return inversions % 2 == 0

def get_successors(state):
    """Returns possible next states from the current state."""
    successors = []
    zero_pos = [(i, row.index(0)) for i, row in enumerate(state) if 0 in row][0]
    
    for move, (dx, dy) in MOVES.items():
        new_x, new_y = zero_pos[0] + dx, zero_pos[1] + dy
        if 0 <= new_x < 3 and 0 <= new_y < 3:
            new_state = [list(row) for row in state]
            new_state[zero_pos[0]][zero_pos[1]], new_state[new_x][new_y] = new_state[new_x][new_y], new_state[zero_pos[0]][zero_pos[1]]
            successors.append((tuple(tuple(row) for row in new_state), 1))  # (state, cost)
    
    return successors

def manhattan_distance(state):
    """Computes the Manhattan distance heuristic."""
    distance = 0
    for x in range(3):
        for y in range(3):
            value = state[x][y]
            if value == 0:
                continue
            goal_x, goal_y = divmod(value - 1, 3)
            distance += abs(x - goal_x) + abs(y - goal_y)
    return distance

def nilsson_sequence_score(state):
    """Computes Nilsson’s Sequence Score heuristic for A*."""
    sequence = [state[0][0], state[0][1], state[0][2], state[1][2], state[2][2],
                state[2][1], state[2][0], state[1][0], state[1][1]]
    
    score = 0
    for i in range(8):
        if sequence[i] + 1 != sequence[i + 1]:
            score += 2  # Sequence score for non-adjacent tiles
    
    return score + 3 * manhattan_distance(state)

def measure_algorithm(algorithm, start_state):
    """Runs an algorithm, measures execution time, and tracks nodes visited."""
    start_time = time.time()
    nodes_visited = algorithm(start_state)
    end_time = time.time()
    return nodes_visited, end_time - start_time

def uniform_cost_search(start):
    """Uniform-Cost Search (UCS) for 8-puzzle."""
    frontier = []
    heapq.heappush(frontier, (0, start))
    explored = set()
    nodes_visited = 0

    while frontier:
        cost, state = heapq.heappop(frontier)
        nodes_visited += 1
        
        if state == GOAL_STATE:
            return nodes_visited

        explored.add(state)
        
        for neighbor, move_cost in get_successors(state):
            if neighbor not in explored:
                heapq.heappush(frontier, (cost + move_cost, neighbor))

    return nodes_visited

def best_first_search(start):
    """Best-First Search using Manhattan Distance heuristic."""
    frontier = []
    heapq.heappush(frontier, (manhattan_distance(start), start))
    explored = set()
    nodes_visited = 0

    while frontier:
        _, state = heapq.heappop(frontier)
        nodes_visited += 1
        
        if state == GOAL_STATE:
            return nodes_visited

        explored.add(state)
        
        for neighbor, _ in get_successors(state):
            if neighbor not in explored:
                heapq.heappush(frontier, (manhattan_distance(neighbor), neighbor))

    return nodes_visited

def a_star_search(start):
    """A* Search using Nilsson’s Sequence Score heuristic."""
    frontier = []
    heapq.heappush(frontier, (nilsson_sequence_score(start), 0, start))  # (f, g, state)
    explored = set()
    nodes_visited = 0

    while frontier:
        _, g, state = heapq.heappop(frontier)
        nodes_visited += 1
        
        if state == GOAL_STATE:
            return nodes_visited

        explored.add(state)
        
        for neighbor, move_cost in get_successors(state):
            if neighbor not in explored:
                new_g = g + move_cost
                heapq.heappush(frontier, (new_g + nilsson_sequence_score(neighbor), new_g, neighbor))

    return nodes_visited

def run_experiments(num_trials=5):
    """Runs multiple trials and collects statistics for each algorithm."""
    results = {
        "UCS": [],
        "Best-First Search": [],
        "A* Search": []
    }

    times = {
        "UCS": [],
        "Best-First Search": [],
        "A* Search": []
    }

    for _ in range(num_trials):
        initial_state = generate_random_state()

        for algo_name, algo_func in [("UCS", uniform_cost_search),
                                     ("Best-First Search", best_first_search),
                                     ("A* Search", a_star_search)]:
            nodes, runtime = measure_algorithm(algo_func, initial_state)
            results[algo_name].append(nodes)
            times[algo_name].append(runtime)

    # Compute statistics
    for algo in results:
        best_nodes = min(results[algo])
        worst_nodes = max(results[algo])
        avg_nodes = sum(results[algo]) / len(results[algo])

        best_time = min(times[algo])
        worst_time = max(times[algo])
        avg_time = sum(times[algo]) / len(times[algo])

        print(f"\n{algo}:")
        print(f"  Best case nodes visited: {best_nodes}")
        print(f"  Worst case nodes visited: {worst_nodes}")
        print(f"  Average nodes visited: {avg_nodes:.2f}")
        print(f"  Best run time: {best_time:.5f} sec")
        print(f"  Worst run time: {worst_time:.5f} sec")
        print(f"  Average run time: {avg_time:.5f} sec")

# Run experiments
run_experiments(5)