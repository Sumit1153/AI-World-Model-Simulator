
import random
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, TensorDataset

# ==========================================
# 1. CONFIGURATION
# ==========================================

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

GRID_SIZE = 8
NUM_SAMPLES = 5000
EPOCHS = 30
BATCH_SIZE = 64

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", DEVICE)


# ==========================================
# 2. ROBOT ENVIRONMENT
# ==========================================

class RobotEnvironment:

    def __init__(self):

        self.grid_size = GRID_SIZE

        self.obstacles = {
            (2, 2), (2, 3), (2, 4),
            (3, 4), (4, 4), (4, 1),
            (5, 5)
        }

        self.start = (1, 1)
        self.goal = (6, 6)

    def step(self, position, action):

        x, y = position

        if action == 0:       # Up
            new_pos = (x, y - 1)

        elif action == 1:     # Down
            new_pos = (x, y + 1)

        elif action == 2:     # Left
            new_pos = (x - 1, y)

        elif action == 3:     # Right
            new_pos = (x + 1, y)

        else:
            new_pos = position

        nx, ny = new_pos

        # Check grid boundary
        if not (0 <= nx < GRID_SIZE and
                0 <= ny < GRID_SIZE):
            new_pos = position

        # Check obstacles
        if new_pos in self.obstacles:
            new_pos = position

        reward = 1 if new_pos == self.goal else 0

        done = new_pos == self.goal

        return new_pos, reward, done


# ==========================================
# 3. DATASET CREATION
# ==========================================

def create_dataset(env):

    X = []
    Y = []

    obstacle_map = np.zeros((GRID_SIZE, GRID_SIZE))

    for ox, oy in env.obstacles:
        obstacle_map[ox, oy] = 1

    obstacle_map = obstacle_map.flatten()

    for _ in range(NUM_SAMPLES):

        robot = (
            random.randint(0, GRID_SIZE - 1),
            random.randint(0, GRID_SIZE - 1)
        )

        goal = env.goal

        action = random.randint(0, 3)

        next_pos, _, _ = env.step(robot, action)

        robot_x = robot[0] / (GRID_SIZE - 1)
        robot_y = robot[1] / (GRID_SIZE - 1)

        goal_x = goal[0] / (GRID_SIZE - 1)
        goal_y = goal[1] / (GRID_SIZE - 1)

        action_one_hot = np.zeros(4)
        action_one_hot[action] = 1

        features = np.concatenate([
            [robot_x, robot_y],
            [goal_x, goal_y],
            action_one_hot,
            obstacle_map
        ])

        target = np.array([
            next_pos[0] / (GRID_SIZE - 1),
            next_pos[1] / (GRID_SIZE - 1)
        ])

        X.append(features)
        Y.append(target)

    return np.array(X, dtype=np.float32), \
           np.array(Y, dtype=np.float32)


# ==========================================
# 4. WORLD MODEL
# ==========================================

class WorldModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(72, 128),
            nn.ReLU(),

            nn.Linear(128, 128),
            nn.ReLU(),

            nn.Linear(128, 2)
        )

    def forward(self, x):

        return self.network(x)


# ==========================================
# 5. MODEL TRAINING
# ==========================================

def train_model(X, Y):

    X = torch.tensor(X, dtype=torch.float32)
    Y = torch.tensor(Y, dtype=torch.float32)

    dataset = TensorDataset(X, Y)

    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size

    train_data, test_data = torch.utils.data.random_split(
        dataset,
        [train_size, test_size]
    )

    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    test_loader = DataLoader(
        test_data,
        batch_size=BATCH_SIZE
    )

    model = WorldModel().to(DEVICE)

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    print("\nStarting training...\n")

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0

        for inputs, targets in train_loader:

            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE)

            predictions = model(inputs)

            loss = criterion(predictions, targets)

            optimizer.zero_grad()

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

        if (epoch + 1) % 5 == 0:

            print(
                f"Epoch [{epoch + 1}/{EPOCHS}] "
                f"Loss: {total_loss / len(train_loader):.6f}"
            )

    # Test model
    model.eval()

    test_loss = 0

    with torch.no_grad():

        for inputs, targets in test_loader:

            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE)

            predictions = model(inputs)

            loss = criterion(predictions, targets)

            test_loss += loss.item()

    print("\nTest Loss:",
          test_loss / len(test_loader))

    torch.save(model.state_dict(), "world_model.pth")

    print("Model saved successfully!")

    return model


# ==========================================
# 6. PREDICT NEXT POSITION
# ==========================================

def predict_next_state(model, env, robot_pos, goal_pos, action):

    obstacle_map = np.zeros((GRID_SIZE, GRID_SIZE))

    for ox, oy in env.obstacles:
        obstacle_map[ox, oy] = 1

    obstacle_map = obstacle_map.flatten()

    action_one_hot = np.zeros(4)
    action_one_hot[action] = 1

    features = np.concatenate([

        np.array(robot_pos) / (GRID_SIZE - 1),

        np.array(goal_pos) / (GRID_SIZE - 1),

        action_one_hot,

        obstacle_map
    ])

    features = torch.tensor(
        features,
        dtype=torch.float32
    ).unsqueeze(0).to(DEVICE)

    model.eval()

    with torch.no_grad():

        prediction = model(features).cpu().numpy()[0]

    prediction = prediction * (GRID_SIZE - 1)

    return prediction


# ==========================================
# 7. AI PATH PLANNING
# ==========================================

def plan_next_action(model, env, robot_pos, goal_pos):

    actions = {
        0: "Up",
        1: "Down",
        2: "Left",
        3: "Right"
    }

    best_action = None
    best_distance = float("inf")

    print("\nChecking possible actions:")

    for action in actions:

        predicted_pos = predict_next_state(
            model,
            env,
            robot_pos,
            goal_pos,
            action
        )

        predicted_pos = np.round(
            predicted_pos
        ).astype(int)

        predicted_pos = np.clip(
            predicted_pos,
            0,
            GRID_SIZE - 1
        )

        predicted_pos = tuple(predicted_pos)

        # Reject predicted obstacle positions
        if predicted_pos in env.obstacles:
            continue

        distance = np.linalg.norm(
            np.array(predicted_pos) -
            np.array(goal_pos)
        )

        print(
            f"{actions[action]} -> "
            f"{predicted_pos}, "
            f"Distance: {distance:.2f}"
        )

        if distance < best_distance:

            best_distance = distance
            best_action = action

    return best_action


# ==========================================
# 8. RUN ROBOT SIMULATION
# ==========================================

def run_simulation(model, env):

    robot_pos = env.start
    goal_pos = env.goal

    path = [robot_pos]

    action_names = {
        0: "Up",
        1: "Down",
        2: "Left",
        3: "Right"
    }

    print("\n================================")
    print(" AI PATH PLANNING SIMULATION")
    print("================================")

    for step_number in range(50):

        if robot_pos == goal_pos:
            break

        print("\nCurrent position:", robot_pos)

        best_action = plan_next_action(
            model,
            env,
            robot_pos,
            goal_pos
        )

        if best_action is None:
            print("No valid action predicted.")
            break

        print("Selected action:", action_names[best_action])

        # Actual environment performs the action
        next_pos, reward, done = env.step(
            robot_pos,
            best_action
        )

        print("Actual next position:", next_pos)

        if next_pos == robot_pos:
            print("Robot did not move. Stopping to avoid looping.")
            break

        robot_pos = next_pos
        path.append(robot_pos)

        if done:
            print("\nGoal reached!")
            break

    else:
        print("\nMaximum steps reached.")

    if robot_pos == goal_pos:
        print("\nSUCCESS: Robot reached the goal!")
    else:
        print("\nRobot did not reach the goal.")

    return path


# ==========================================
# 9. VISUALIZE ROBOT PATH
# ==========================================

def visualize_path(env, path):

    grid = np.zeros((GRID_SIZE, GRID_SIZE))

    for ox, oy in env.obstacles:
        grid[oy, ox] = 1

    plt.figure(figsize=(8, 8))

    plt.imshow(
        grid,
        cmap="Greys",
        origin="upper"
    )

    # Draw path
    path_x = [p[0] for p in path]
    path_y = [p[1] for p in path]

    plt.plot(
        path_x,
        path_y,
        marker="o",
        linewidth=2,
        label="Robot Path"
    )

    # Start
    plt.scatter(
        env.start[0],
        env.start[1],
        color="green",
        s=150,
        label="Start"
    )

    # Goal
    plt.scatter(
        env.goal[0],
        env.goal[1],
        color="red",
        s=150,
        label="Goal"
    )

    plt.xticks(range(GRID_SIZE))
    plt.yticks(range(GRID_SIZE))

    plt.grid(True)

    plt.title("AI World Model Robot Simulation")

    plt.legend()

    plt.show()


# ==========================================
# 10. MAIN FUNCTION
# ==========================================

def main():

    print("\n================================")
    print(" AI WORLD MODEL SIMULATOR")
    print("================================")

    env = RobotEnvironment()

    print("Robot starting position:", env.start)
    print("Robot goal:", env.goal)

    # Create dataset
    print("\nCreating training dataset...")

    X, Y = create_dataset(env)

    print("Dataset created successfully!")
    print("Input shape:", X.shape)
    print("Output shape:", Y.shape)

    # Train model
    model = train_model(X, Y)

    # Test prediction
    print("\n================================")
    print(" TESTING WORLD MODEL")
    print("================================")

    predicted = predict_next_state(
        model,
        env,
        env.start,
        env.goal,
        3
    )

    predicted = np.round(predicted, 2)

    actual, reward, done = env.step(env.start, 3)

    print("Current position:", env.start)
    print("Action: Right")
    print("Predicted next position:", predicted)
    print("Actual next position:", actual)

    # Run path planning
    path = run_simulation(model, env)

    # Visualize
    visualize_path(env, path)

    print("\n================================")
    print(" PROJECT EXECUTION COMPLETED")
    print("================================")


if __name__ == "__main__":
    main()
