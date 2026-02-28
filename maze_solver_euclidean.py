import heapq  # For priority queue
import math   # For sqrt function in Euclidean distance

# ========== HEURISTIC FUNCTIONS ==========

def manhattan(pos1, pos2):
    """Calculate Manhattan distance between two points"""
    x1, y1 = pos1
    x2, y2 = pos2
    return abs(x1 - x2) + abs(y1 - y2)

def euclidean(pos1, pos2):
    """Calculate Euclidean distance between two points"""
    x1, y1 = pos1
    x2, y2 = pos2
    return math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)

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
        """Get all valid neighboring positions (4-direction)"""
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

# ========== A* SEARCH ALGORITHM WITH EUCLIDEAN HEURISTIC ==========

def astar_search_euclidean(maze):
    """
    A* search algorithm using EUCLIDEAN distance heuristic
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
    
    # Calculate initial heuristic for start node
    start_h = euclidean(maze.start, maze.goal)
    
    # Add start node to open list
    heapq.heappush(open_list, (start_h, start_node))  # f = g + h, g=0 so f = h
    
    # Dictionaries to store scores
    g_score = {maze.start: 0}
    f_score = {maze.start: start_h}  # f = g + h
    
    # For path reconstruction
    came_from = {}
    
    print("\n🔍 Starting A* Search with EUCLIDEAN heuristic...")
    print(f"  From: {maze.start}")
    print(f"  To: {maze.goal}")
    
    step = 0
    
    while open_list:
        step += 1
        # Get node with lowest f score
        current = heapq.heappop(open_list)[1]
        
        # Print progress every few steps
        if step % 5 == 0:
            print(f"  Step {step}: Exploring {current.position} (f={current.f:.2f})")
        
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
                
                # USING EUCLIDEAN DISTANCE HERE!
                h_score = euclidean(neighbor_pos, maze.goal)
                
                f_score[neighbor_pos] = tentative_g + h_score
                
                # Add to open list
                neighbor_node = Node(neighbor_pos, current)
                neighbor_node.g = tentative_g
                neighbor_node.h = h_score
                neighbor_node.f = tentative_g + h_score
                
                heapq.heappush(open_list, (f_score[neighbor_pos], neighbor_node))
    
    # No path found
    print("❌ No path exists from start to goal!")
    return None

# ========== A* SEARCH WITH MANHATTAN (FOR COMPARISON) ==========

def astar_search_manhattan(maze):
    """
    A* search algorithm using MANHATTAN distance heuristic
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
    
    # Calculate initial heuristic for start node
    start_h = manhattan(maze.start, maze.goal)
    
    # Add start node to open list
    heapq.heappush(open_list, (start_h, start_node))
    
    # Dictionaries to store scores
    g_score = {maze.start: 0}
    f_score = {maze.start: start_h}
    
    # For path reconstruction
    came_from = {}
    
    print("\n🔍 Starting A* Search with MANHATTAN heuristic...")
    print(f"  From: {maze.start}")
    print(f"  To: {maze.goal}")
    
    step = 0
    
    while open_list:
        step += 1
        current = heapq.heappop(open_list)[1]
        
        if step % 5 == 0:
            print(f"  Step {step}: Exploring {current.position} (f={current.f:.2f})")
        
        if current.position == maze.goal:
            print(f"✅ Goal found after exploring {step} positions!")
            
            path = []
            while current:
                path.append(current.position)
                current = current.parent
            path.reverse()
            return path
        
        closed_set.add(current.position)
        
        for neighbor_pos in maze.get_neighbors(current.position):
            if neighbor_pos in closed_set:
                continue
            
            tentative_g = g_score[current.position] + 1
            
            if neighbor_pos not in g_score or tentative_g < g_score[neighbor_pos]:
                came_from[neighbor_pos] = current.position
                g_score[neighbor_pos] = tentative_g
                
                # USING MANHATTAN DISTANCE HERE!
                h_score = manhattan(neighbor_pos, maze.goal)
                
                f_score[neighbor_pos] = tentative_g + h_score
                
                neighbor_node = Node(neighbor_pos, current)
                neighbor_node.g = tentative_g
                neighbor_node.h = h_score
                neighbor_node.f = tentative_g + h_score
                
                heapq.heappush(open_list, (f_score[neighbor_pos], neighbor_node))
    
    print("❌ No path exists from start to goal!")
    return None

# ========== CREATE TEST MAZES ==========

def create_simple_maze():
    """Create a simple 3x3 maze"""
    maze = Maze(3, 3)
    maze.set_start(0, 0)
    maze.set_goal(2, 2)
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

# ========== MAIN PROGRAM TO COMPARE BOTH ==========

def main():
    """Main function to compare Manhattan vs Euclidean"""
    
    print("=" * 60)
    print("COMPARING MANHATTAN VS EUCLIDEAN HEURISTICS")
    print("=" * 60)
    
    # Create test maze
    maze = create_maze_with_walls()
    
    print("\n📌 TEST MAZE:")
    maze.display()
    
    # Test with Manhattan
    print("\n" + "-" * 60)
    print("📊 TESTING MANHATTAN HEURISTIC")
    print("-" * 60)
    path_manhattan = astar_search_manhattan(maze)
    if path_manhattan:
        print(f"  Path found: {path_manhattan}")
        print(f"  Path length: {len(path_manhattan)} steps")
        maze.display(path_manhattan)
    
    # Test with Euclidean
    print("\n" + "-" * 60)
    print("📊 TESTING EUCLIDEAN HEURISTIC")
    print("-" * 60)
    path_euclidean = astar_search_euclidean(maze)
    if path_euclidean:
        print(f"  Path found: {path_euclidean}")
        print(f"  Path length: {len(path_euclidean)} steps")
        maze.display(path_euclidean)
    
    # Compare results
    print("\n" + "=" * 60)
    print("📊 COMPARISON RESULTS")
    print("=" * 60)
    
    if path_manhattan and path_euclidean:
        print(f"Manhattan path length: {len(path_manhattan)} steps")
        print(f"Euclidean path length: {len(path_euclidean)} steps")
        
        if len(path_manhattan) == len(path_euclidean):
            print("✅ Both heuristics found paths of equal length!")
        else:
            print(f"📏 Difference: {abs(len(path_manhattan) - len(path_euclidean))} steps")
    
    print("\n" + "=" * 60)
    print("✅ PROGRAM COMPLETED")
    print("=" * 60)

# Run the program
if __name__ == "__main__":
    main()