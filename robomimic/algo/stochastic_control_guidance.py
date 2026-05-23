import torch
import numpy as np
from tqdm import tqdm

from safediffusion.algo.plan import ReferenceTrajectory

def stochastic_control_guidance(naction, noise_pred, t, noise_scheduler, inputs, horizon_config, eval_env, backup_policy):

    """
    step1: sample epsilon value from the diffusion model
    step2: sample N random perturbation directions
    step3: for each epsilon + perturbation, compute the denoised action
    step4: for each denoised action, compute the weights according to the collision avoidance model
    step5: for each denoised action, also rollout and compute the final state
    step6: if final state is collision free, then sample k from a uniform distribution and also evaluate J(k,x_t) and g(k,x_t)
    step6: return the final action using path integral control
    """

    To = horizon_config.observation_horizon
    Ta = horizon_config.action_horizon
    Tp = horizon_config.prediction_horizon

    # step1: sample epsilon value from the diffusion model
    epsilon = noise_pred # (1, Tp, A)
    B, Tp, A = epsilon.shape

    x0 = inputs['obs']['flat'][0][-1].cpu().numpy()
    target_pos = inputs['goal']['flat'][0][-1].cpu().numpy()

    N_mppi_steps = 5
    opt_dim = len(backup_policy.opt_dim)
    lambda_ = 0.2
    constraint_coeff = 100

    mean_perturbation = np.zeros(Tp * A + opt_dim)
    cov_perturbation = np.eye(Tp * A + opt_dim)

    for mppi_step in tqdm(range(N_mppi_steps)):
        # step2: sample N random perturbation directions
        N = 10
        N_K = 5
        perturbations = np.random.multivariate_normal(mean_perturbation, cov_perturbation, size=N) # (N, Tp, A)
        K = np.random.multivariate_normal(
            mean_perturbation[-opt_dim:], cov_perturbation[-opt_dim:, -opt_dim:], size=N_K*N
        ).reshape(N, N_K, opt_dim)

        K = np.clip(K, -1, 1)

        all_epsilons = epsilon.repeat(N, 1, 1) # (N, Tp, A)

        sigma_t = 0.2
        all_epsilons += sigma_t * torch.Tensor(perturbations[:, :-opt_dim].reshape(N, Tp, A)).to(epsilon.device)

        # step3: for each epsilon + perturbation, compute the denoised action
        all_actions = noise_scheduler.step(
            model_output=all_epsilons,
            timestep=t,
            sample=naction,
        ).pred_original_sample

        all_traj_objectives = []
        all_K_x_objectives = []
        all_K_x_constraints = []
    
        # rollout the denoised action
        for i in range(N):
            obs  = eval_env.reset() # dummyentry point
            obs  = eval_env.set_state(pos = x0[:2], vel = x0[2:])
            goal = eval_env.set_goal(pos = target_pos[:2] + eval_env.robotqpos_to_worldpos)

            curr_trajectory = [x0]
            for t in range(Ta):
                action = all_actions[i, t].cpu().numpy()
                obs, _, _, _ = eval_env.step(action)
                curr_trajectory.append(obs['flat'][-1])

            obs_dict = {
                'flat': obs['flat'][-1],
                'zonotope': obs['zonotope']
            }

            obs_dict, goal_dict = backup_policy.process_observation_and_goal_for_TO(
                obs_dict = obs_dict,
                goal_dict = goal, 
            )

            problem_data = backup_policy._prepare_problem_data(
                obs_dict = obs_dict,
                goal_dict = goal_dict,
            )

            curr_trajectory = np.array(curr_trajectory)

            t_des  = torch.linspace(0, eval_env.unwrapped_env.sim.model.opt.timestep*Ta, Ta+1)
            x_des  = torch.Tensor(curr_trajectory[:, :2])
            dx_des = torch.Tensor(curr_trajectory[:, 2:])

            plan = ReferenceTrajectory(t_des=t_des, x_des=x_des, dx_des=dx_des, dtype=float)
            collision_free = not backup_policy.collision_check(plan, obs_dict)

            all_traj_objectives.append(-1 if collision_free else 1)

            # opt_dim = problem_data["meta"]["n_optvar"]
            # k_mean, k_cov = mppi_optimize_with_mean_update(
            #     J = lambda k: backup_policy._compute_objective(k, problem_data)[0],
            #     g = lambda k: torch.max(backup_policy._compute_constraints(k, problem_data)[0]).numpy(),
            #     lambda_ = 0.2,
            #     num_samples = 50,
            #     max_iters = 10,
            #     tol = 1e-4,
            #     init_mean = np.zeros(opt_dim) * 2 - 1,
            # )

            K_x_objectives = []
            K_x_constraints = []

            for j in range(N_K):
                k = K[i, j]
                k = torch.Tensor(k)

                J = backup_policy._compute_objective(k, problem_data)[0]
                g = torch.max(backup_policy._compute_constraints(k, problem_data)[0]).cpu().numpy()

                K_x_objectives.append(J)
                K_x_constraints.append(g * constraint_coeff if g >= 0 else g)

            all_K_x_objectives.append(K_x_objectives)
            all_K_x_constraints.append(K_x_constraints)

        all_K_x_objectives = np.array(all_K_x_objectives)
        all_K_x_constraints = np.array(all_K_x_constraints)
        all_traj_objectives = np.array(all_traj_objectives)

        all_traj_objectives = all_traj_objectives.reshape(N, 1).repeat(N_K, 1).reshape(N * N_K)
        all_K_x_objectives = all_K_x_objectives.reshape(N * N_K)
        all_K_x_constraints = all_K_x_constraints.reshape(N * N_K)

        samples = []
        for i in range(N):
            for j in range(N_K):
                samples.append(np.concatenate([perturbations[i][:-opt_dim], K[i, j]]))

        samples = np.array(samples)
        sample_objectives = all_traj_objectives + all_K_x_objectives + all_K_x_constraints

        valid_samples = samples # [all_K_x_constraints < 0]
        valid_costs = sample_objectives # [all_K_x_constraints < 0]

        weights = np.exp(-valid_costs / lambda_)
        weights /= np.sum(weights)  # Normalize weights

        new_mean = np.sum(valid_samples.T * weights, axis=1)
        new_cov = np.sum(
            [
                w * np.outer((sample - new_mean), (sample - new_mean))
                for sample, w in zip(valid_samples, weights)
            ],
            axis=0,
        )

        mean_perturbation = new_mean

    # print(mean_perturbation.shape)
    # print(cov_perturbation, cov_perturbation.shape)
    # print(all_K_x_objectives)
    # print(all_K_x_constraints)
    # print(all_traj_objectives)

    # assert False

    new_epsilon = epsilon + sigma_t*torch.Tensor(mean_perturbation[:-opt_dim].reshape(*epsilon.shape)).to(epsilon.device)
    new_K = torch.Tensor(mean_perturbation[-opt_dim:])

    print(new_epsilon.shape, new_K)

    all_actions = noise_scheduler.step(
        model_output=new_epsilon,
        timestep=t,
        sample=naction,
    ).pred_original_sample

    obs  = eval_env.reset() # dummyentry point
    obs  = eval_env.set_state(pos = x0[:2], vel = x0[2:])
    goal = eval_env.set_goal(pos = target_pos[:2] + eval_env.robotqpos_to_worldpos)

    curr_trajectory = [x0]
    for t in range(Ta):
        action = all_actions[0, t].cpu().numpy()
        obs, _, _, _ = eval_env.step(action)
        curr_trajectory.append(obs['flat'][-1])

    obs_dict = {
        'flat': obs['flat'][-1],
        'zonotope': obs['zonotope']
    }

    obs_dict, goal_dict = backup_policy.process_observation_and_goal_for_TO(
        obs_dict = obs_dict,
        goal_dict = goal, 
    )

    problem_data = backup_policy._prepare_problem_data(
        obs_dict = obs_dict,
        goal_dict = goal_dict,
    )

    curr_trajectory = np.array(curr_trajectory)

    t_des  = torch.linspace(0, eval_env.unwrapped_env.sim.model.opt.timestep*Ta, Ta+1)
    x_des  = torch.Tensor(curr_trajectory[:, :2])
    dx_des = torch.Tensor(curr_trajectory[:, 2:])

    plan = ReferenceTrajectory(t_des=t_des, x_des=x_des, dx_des=dx_des, dtype=float)
    collision_free = not backup_policy.collision_check(plan, obs_dict)

    g = torch.max(backup_policy._compute_constraints(new_K, problem_data)[0]).cpu().numpy()

    info = {
        "status": 0 if (collision_free and g < 0) else -1,
        "status_msg": "All good" if (collision_free and g < 0) else "Collision detected",
    }

    return new_epsilon, new_K.to(epsilon.device), info