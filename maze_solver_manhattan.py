import heapq  # For priority queue

# ========== HELPER FUNCTIONS ==========

def manhattan(pos1, pos2):
    """Calculate Manhattan distance between two points"""
    x1, y1 = pos1
    x2, y2 = pos2
    return abs(x1 - x2) + abs(y1 - y2)

def euclidean(pos1, pos2):
    """Calculate Euclidean distance between two points (alternative heuristic)"""
    x1, y1 = pos1
    x2, y2 = pos2
    return ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5

# ========== NODE CLASS ==========

class Node:
    """Represents a position in the maze during search"""
    def __init__(self, position, parent=None):
        self.position = position  # (x, y) tuple
        self.parent = parent      # How we got here
        self.g = 0                 # Cost from start to this node
        self.h = 0                 # Heuristic cost to goal
        self.f = 0                 # Total cost (g + h)
    
    def __eq__(self, other):
        """Check if two nodes are equal (same position)"""
        return self.position == other.position
    
    def __lt__(self, other):
        """Compare nodes by f score (for priority queue)"""
        return self.f < other.f
    
    def __repr__(self):
        """String representation"""
        return f"Node({self.position})"

# ========== MAZE CLASS ==========

class Maze:
    """Represents the maze/grid"""
    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.walls = []  # List of wall positions
        self.start = None
        self.goal = None
    
    def set_start(self, x, y):
        """Set start position"""
        self.start = (x, y)
    
    def set_goal(self, x, y):
        """Set goal position"""
        self.goal = (x, y)
    
    def add_wall(self, x, y):
        """Add a wall at position (x, y)"""
        self.walls.append((x, y))
    
    def is_valid(self, x, y):
        """Check if position is within bounds and not a wall"""
        # Check if within bounds
        if x < 0 or x >= self.width or y < 0 or y >= self.height:
            return False
        # Check if it's a wall
        if (x, y) in self.walls:
            return False
        return True
    
    def get_neighbors(self, pos):
        """Get all valid neighboring positions"""
        x, y = pos
        neighbors = []
        
        # Check 4 directions: right, left, down, up
        directions = [(1, 0), (-1, 0), (0, 1), (0, -1)]
        
        for dx, dy in directions:
            new_x, new_y = x + dx, y + dy
            if self.is_valid(new_x, new_y):
                neighbors.append((new_x, new_y))
        
        return neighbors
    
    def display(self, path=None):
        """Print the maze with optional path"""
        print("\n" + "=" * (self.width * 2 + 1))
        
        for y in range(self.height):
            row = "|"
            for x in range(self.width):
                if (x, y) == self.start:
                    row += "S|"
                elif (x, y) == self.goal:
                    row += "G|"
                elif (x, y) in self.walls:
                    row += "#|"
                elif path and (x, y) in path:
                    row += "*|"
                else:
                    row += " |"
            print(row)
        
        print("=" * (self.width * 2 + 1))

# ========== A* SEARCH ALGORITHM ==========

def astar_search(maze):
    """
    A* search algorithm to find shortest path from start to goal
    
    Args:
        maze: Maze object with start, goal, and walls
    
    Returns:
        path: List of positions from start to goal, or None if no path
    """
    
    # Check if start and goal are set
    if maze.start is None or maze.goal is None:
        print("Error: Start or goal not set!")
        return None
    
    # Check if start or goal is a wall
    if maze.start in maze.walls:
        print("Error: Start position is a wall!")
        return None
    
    if maze.goal in maze.walls:
        print("Error: Goal position is a wall!")
        return None
    
    # Create start and goal nodes
    start_node = Node(maze.start)
    goal_node = Node(maze.goal)
    
    # Initialize open list (priority queue) and closed set
    open_list = []
    closed_set = set()
    
    # Add start node to open list
    heapq.heappush(open_list, (start_node.f, start_node))
    
    # Dictionaries to store scores
    g_score = {maze.start: 0}
    f_score = {maze.start: manhattan(maze.start, maze.goal)}
    
    # For path reconstruction
    came_from = {}
    
    print("\n🔍 Starting A* Search...")
    print(f"  From: {maze.start}")
    print(f"  To: {maze.goal}")
    
    step = 0
    
    while open_list:
        step += 1
        # Get node with lowest f score
        current = heapq.heappop(open_list)[1]
        
        # Print progress every few steps
        if step % 5 == 0:
            print(f"  Step {step}: Exploring {current.position}")
        
        # Check if we reached the goal
        if current.position == maze.goal:
            print(f"✅ Goal found after exploring {step} positions!")
            
            # Reconstruct path
            path = []
            while current:
                path.append(current.position)
                current = current.parent
            path.reverse()  # Start to goal
            
            return path
        
        # Add current to closed set
        closed_set.add(current.position)
        
        # Check all neighbors
        for neighbor_pos in maze.get_neighbors(current.position):
            if neighbor_pos in closed_set:
                continue
            
            # Calculate new g score (assuming unit cost)
            tentative_g = g_score[current.position] + 1
            
            # If neighbor not in open list or we found better path
            if neighbor_pos not in g_score or tentative_g < g_score[neighbor_pos]:
                # Update scores
                came_from[neighbor_pos] = current.position
                g_score[neighbor_pos] = tentative_g
                h_score = euclidean(neighbor_pos, maze.goal)
                f_score[neighbor_pos] = tentative_g + h_score
                
                # Add to open list
                neighbor_node = Node(neighbor_pos, current)
                heapq.heappush(open_list, (f_score[neighbor_pos], neighbor_node))
    
    # No path found
    print("❌ No path exists from start to goal!")
    return None

# ========== CREATE TEST MAZES ==========

def create_simple_maze():
    """Create a simple 3x3 maze"""
    maze = Maze(3, 3)
    maze.set_start(0, 0)
    maze.set_goal(2, 2)
    # No walls - direct path
    return maze

def create_maze_with_walls():
    """Create a 5x5 maze with walls"""
    maze = Maze(5, 5)
    maze.set_start(0, 0)
    maze.set_goal(4, 4)
    
    # Add some walls
    walls = [
        (1, 1), (1, 2), (1, 3),  # Vertical wall
        (3, 1), (3, 2), (3, 3),  # Another wall
        (2, 3)                    # Single wall
    ]
    
    for wall in walls:
        maze.add_wall(wall[0], wall[1])
    
    return maze

def create_impossible_maze():
    """Create a maze with no path to goal"""
    maze = Maze(3, 3)
    maze.set_start(0, 0)
    maze.set_goal(2, 2)
    
    # Block all paths to goal
    maze.add_wall(0, 1)
    maze.add_wall(1, 0)
    maze.add_wall(1, 1)
    maze.add_wall(1, 2)
    maze.add_wall(2, 1)
    
    return maze

# ========== MAIN PROGRAM ==========

def main():
    """Main function to run the maze solver"""
    
    print("=" * 50)
    print("MAZE SOLVER USING A* SEARCH")
    print("=" * 50)
    
    # Test Case 1: Simple maze (should find path)
    print("\n📌 TEST CASE 1: Simple 3x3 maze")
    maze1 = create_simple_maze()
    maze1.display()
    path1 = astar_search(maze1)
    if path1:
        print(f"  Path found: {path1}")
        print(f"  Path length: {len(path1)} steps")
        maze1.display(path1)
    else:
        print("  No path found!")
    
    # Test Case 2: Maze with walls (should find path around them)
    print("\n" + "=" * 50)
    print("\n📌 TEST CASE 2: 5x5 maze with walls")
    maze2 = create_maze_with_walls()
    maze2.display()
    path2 = astar_search(maze2)
    if path2:
        print(f"  Path found: {path2}")
        print(f"  Path length: {len(path2)} steps")
        maze2.display(path2)
        
        # Print directions
        print("\n  📍 Directions:")
        for i in range(len(path2) - 1):
            current = path2[i]
            next_pos = path2[i + 1]
            if next_pos[0] > current[0]:
                dir = "RIGHT"
            elif next_pos[0] < current[0]:
                dir = "LEFT"
            elif next_pos[1] > current[1]:
                dir = "DOWN"
            else:
                dir = "UP"
            print(f"     {i+1}. Move {dir} to {next_pos}")
    else:
        print("  No path found!")
    
    # Test Case 3: Impossible maze (should return None)
    print("\n" + "=" * 50)
    print("\n📌 TEST CASE 3: Maze with no path")
    maze3 = create_impossible_maze()
    maze3.display()
    path3 = astar_search(maze3)
    if path3:
        print(f"  Path found: {path3}")
        maze3.display(path3)
    else:
        print("  ✅ Correctly detected: No path exists!")
    
    print("\n" + "=" * 50)
    print("✅ PROGRAM COMPLETED")
    print("=" * 50)

# Run the program
if __name__ == "__main__":
    main()