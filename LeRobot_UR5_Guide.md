# LeRobot Project: From Simulation to Real-World Deployment with UR5

This document summarizes the key concepts, workflows, and steps for using the `lerobot` framework, from understanding its simulation environments to the process of controlling a real-world UR5 robot.

## 1. Project Overview & Simulation Environments

- **LeRobot Framework:** A PyTorch-based robotics library from Hugging Face designed to make real-world robotics more accessible.
- **Core Technology:** It is built on top of **`gymnasium`**, a standard API for reinforcement learning environments. This ensures that different environments and AI policies can communicate using a common interface (`step`, `reset`).
- **Physics Engine:** The underlying physics for most simulations is handled by **MuJoCo**, a fast and accurate physics simulator ideal for robotics.
- **Key Simulation Environments:** `lerobot` provides access to several pre-built simulation environments, which can be thought of as different "games" or "challenge levels" for an AI to solve.
    - **PushT:** A simple 2D task, great for quick tests and "hello world" experiments in robotics.
    - **ALOHA:** An advanced 3D simulation of a dual-arm robot for complex manipulation.
    - **LIBERO:** A comprehensive benchmark (a "tournament") with over 100 tasks designed to evaluate a model's ability to learn and transfer knowledge over its lifetime.

## 2. How VLA Policies and Evaluation Work

- **VLA (Vision-Language-Action) Models:** These are advanced AI "brains" (e.g., SmolVLA, π₀) that take two main inputs: an **image** (from a camera) and a **text instruction** (the goal). Their output is an **action** for the robot to take.
- **Headless Evaluation:** When running `lerobot-eval` inside Docker, the process is "headless" (no graphical window pops up). The simulation renders frames as raw pixel data (`rgb_array`) in the background.
- **Evaluation Process:**
    1.  The script loads a specific task from a benchmark like LIBERO.
    2.  The environment provides the VLA with a camera image and the task's pre-defined text instruction (e.g., "pick up the red bowl").
    3.  The VLA performs **inference** (a computationally heavy "thinking" process) to decide on the best action.
    4.  The action is sent to the simulation, the world updates, and the process repeats.
    5.  All rendered frames are saved and stitched into an `.mp4` video at the end, which serves as the visual record of the evaluation.

## 3. How a VLA Controls a Robot: The "Action Space"

- **VLA Output is Just Numbers:** A VLA's raw output is simply a vector of numbers (e.g., `[0.1, -0.5, 0.8, ...]`).
- **The "Action Space" Gives Meaning:** The **environment** defines an `action_space`, which is a contract that specifies what these numbers mean. Common control modes in robotics are:
    - **Joint Control:** Each number in the vector corresponds to a target angle or velocity for one of the robot's joints.
    - **End-Effector (Cartesian) Control:** The vector represents the desired *change* in the gripper's 3D position and orientation. **This is what LIBERO uses.**
- **Division of Labor:**
    - **The VLA (Brain):** Acts as a **target-setter**. It outputs *where* it wants a part of the robot to go (e.g., "I want the gripper here").
    - **The Simulator/Driver (Muscles):** Takes the VLA's target and calculates the low-level motor torques/velocities required to achieve it, often using internal PID controllers.
- **How it Learns:** The VLA learns to output the correct vector of numbers by being trained on demonstration data that uses the exact same action space. It learns to mimic the expert actions from the training dataset.

## 4. Creating a Custom UR5 Environment

To use a UR5 robot, you must create a `gymnasium` environment for it.

- **Option A (From Scratch):**
    1.  **Get a Model:** Find a 3D model of the UR5 and its gripper, preferably in MuJoCo's MJCF format.
    2.  **Create a Scene:** Write an XML file to define the simulation world, including your UR5 model, objects, lighting, and cameras.
    3.  **Write the Logic:** Create a Python class that inherits from `gym.Env` and implements the `step`, `reset`, and `render` functions using MuJoCo's Python API. This class defines the environment's action space and reward function.
    4.  **Integrate with LeRobot:** Register your new environment with `gymnasium` and create a corresponding `EnvConfig` dataclass in `lerobot`'s configuration files.

- **Option B (Recommended Shortcut):**
    1.  Find an existing GitHub repository that already provides a UR5+gripper `gymnasium` environment.
    2.  Install that repository's package.
    3.  Follow **Step 4 (Integrate with LeRobot)** from the "From Scratch" method, pointing your new `EnvConfig` class to the `gym_id` provided by the external repository.
    4.  **Important Detail:** You will likely still need to edit the external repository's XML scene files to customize object placements, tables, and camera angles for your specific task.

## 5. Controlling a REAL UR5 Robot (The Sim-to-Real Challenge)

This is the ultimate goal, but it is complex and carries significant safety risks.

- **The Challenge:** The "sim-to-real gap" means a policy trained in a perfect simulation may fail in the real world due to noise, latency, and physics differences.
- **The Workflow:** You must write a custom Python application that runs a **real-world control loop**.
    1.  **Use Drivers:** Interface with the real UR5 (e.g., via its RTDE interface) and the real camera (e.g., via OpenCV).
    2.  **The Loop:**
        - **Sense:** Get the current image and joint angles from the real hardware.
        - **Pre-process:** Resize and normalize sensor data to *exactly* match the format the VLA was trained on.
        - **Infer:** Feed the data to the VLA to get the target `action`.
        - **Post-process:** Convert the VLA's normalized output into a real command (e.g., angles in radians) that the UR5 driver understands.
        - **Act:** Send the command to the real robot.

- **CRITICAL - Safety & Best Practices:**
    - **DANGER:** Real industrial robots are powerful and can cause serious harm. AI policies can be unpredictable.
    - **E-Stop:** Always have a physical emergency stop button ready.
    - **Start Slow:** Always begin testing at a very low percentage of the robot's maximum speed.
    ## 6. Interactive vs. Headless Rendering

- **Default Headless Mode:** LeRobot and its evaluation scripts are primarily designed for "headless" rendering (no graphical window). This is crucial for:
    - Running on servers or in Docker containers without a display.
    - Achieving maximum computational speed for large-scale experiments.
    - Generating reproducible video artifacts (`.mp4` files) as the primary form of visualization.

- **Enabling Interactive Rendering (Advanced):** While not supported out-of-the-box, it is theoretically possible to run simulations with a visible, interactive renderer, but it requires significant modifications:
    - **Code Modification:** You would need to edit the `lerobot` source code, specifically changing the `render_mode` from `"rgb_array"` to `"human"` in the relevant `EnvConfig` dataclasses (e.g., in `lerobot/src/lerobot/envs/configs.py`). You might also need to adjust how the `lerobot-eval` script handles the `render()` function's output.
    - **Execution Environment:** You cannot run interactive rendering within a standard Docker container. You would need to install `lerobot` and its dependencies directly on a host machine with a graphical desktop environment (e.g., Ubuntu Desktop) and ensure proper graphics drivers and libraries are installed.

- **Conclusion:** The framework's design prioritizes headless execution and video output. Attempting interactive rendering involves complex modifications and a different setup, making it an advanced, unsupported feature.

- **An Alternative for Docker: X11 Forwarding:** For advanced users, it's possible to get a GUI window from a Docker container using X11 forwarding. This is complex but avoids needing a full desktop installation.
    - **Concept:** It "forwards" the GUI from the container to your host machine's display server.
    - **Requirements:**
        1. **Host Setup:** Your host machine must have an X server (standard on Linux desktops, requires XQuartz on macOS or VcXsrv on Windows).
        2. **Docker Image:** The `lerobot` Docker image must be rebuilt with X11 client libraries installed (e.g., `libx11-6`, `libxext6`, etc.).
        3. **Docker Command:** The `docker run` command must be modified to share the display, e.g., `-e DISPLAY=$DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix`.
        4. **Code Modification:** You *still* need to modify the `lerobot` code to use `render_mode="human"`. X11 forwarding only works if the application attempts to create a window.
