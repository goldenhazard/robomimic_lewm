# Safemimic

Safety Filter for Imitation Learning Policy

1. pip install -e .
2. pip install einops, imageio, pandas, gym==0.23.1, numpy-stl, mat4py
3. Go to d4rl and download, pip install
4. pip install -e . robosuite
5. I have to give the robosuite switchingcontroller
6. sudo apt-get install patchelf


### How to run safety filter experiments
1. We assume that you already have the trained policy that is the output of the robomimic/scripts/train.py. First, you should have the learned policy that is the output of the robomimic/train.py. Let's say that it is named `Diffusion_epoch_1000.pth`
2. Tune the configuration file for your experiment. Please go to <safediffusion_arm/franka/exps/> folder. You would have multiple .json files. Please take one .json file (e.g., `config_cont_head_plan.json`) and copy-paste to create your own .json file. For each json file, you SHOULD only tune following values
   - safety.exp_name :: the name of the experiment
   - safety.output_dir :: the path where your result would be saved
   - safety.policy_path :: the path to your trained policy configured at Step 1 (e.g., `/path/to/your/model/Diffusion_epoch_1000.pth`
   - safety.filter.n_head :: the action horizon (I recommend trying 8 <= x <= 16), default is 8
3. Run the experiment
   ```
   # If you want to evaluate the learned policy WITHOUT safety filter
   python safediffusion_arm/franka/scripts/run_safety_filter.py --config $path/to/your/config/file$ --mode diffusion --end_seed 50 --rollout_horizon 1500
   # If you want to evaluate the learned policy WITH safety filter
   python safediffusion_arm/franka/scripts/run_safety_filter.py --config $path/to/your/config/file$ --mode safety_filter --end_seed 50 --rollout_horizon 1500
   ```
   You can use other flags by calling --help flag.
   One important tip is when you use ACT policy please use following command
   ```
   python safediffusion_arm/franka/scripts/run_safety_filter --config $path/to/your/config/file$ --mode safety_filter --end_seed 50 --rollout_horizon 1500 --deterministic_torch False
   ```
4. view result
   You would get a stats.json file that delineates the success rate, unsafe rate, and other useful stats.

### What result do we want
1. We want learned policy acts with high success rate but a lot of safety violations.
2. And we want, with safety filter, has a higher success rate but no safety violations.
