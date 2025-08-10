% --- Evaluation Script for the Constrained DRL Agent ---

% Clear workspace and command window
clear; clc; close all;

% Add current folder to path to access other scripts
% This assumes you are running this script from the 'matlab_version' directory
% or the directory is on the MATLAB path.

% 1. Load Trained Agent and Environment
% ---------------------------------------
% Load the agent saved by train_agent.m
try
    load('matlab_version/trained_agent.mat', 'agent');
catch
    error('Could not find trained_agent.mat. Please run train_agent.m first.');
end

% Create a fresh environment for evaluation
env = EnergySystemEnv();
% Set the environment to use test data (days 21-31 of each month)
env.TRAIN = false;

% Extract the critic from the agent. We need the critic to find the action
% that maximizes the Q-value.
critic = getCritic(agent);
% The rlTD3Agent has two critics, we'll use the first one.
critic = critic{1};

% 2. Set up Simulation
% --------------------
num_test_episodes = 5;
all_rewards = zeros(num_test_episodes, 1);

fprintf('Starting evaluation for %d episodes...\n', num_test_episodes);
fprintf('Note: Each step requires solving a MIP, so this will be slow.\n');


% 3. Run Simulation Loop
% ----------------------
for i = 1:num_test_episodes

    obs = env.reset();
    isDone = false;
    episode_reward = 0;
    t = 0;

    fprintf('--- Episode %d ---\n', i);

    while ~isDone
        fprintf('  Step %d...', t);

        % Get the optimal, constrained action by solving the MIP
        % This is the key step of the evaluation
        action = get_constrained_action(critic, obs, env);

        % Apply the action to the environment
        [next_obs, reward, isDone, ~] = env.step(action);

        % Log results
        episode_reward = episode_reward + reward;

        % Update state and time
        obs = next_obs;
        t = t + 1;
    end

    all_rewards(i) = episode_reward;
    fprintf('\nEpisode %d finished. Total Reward: %.2f\n', i, episode_reward);

end

% 4. Display Results
% ------------------
fprintf('\n--- Evaluation Complete ---\n');
fprintf('Average reward over %d episodes: %.2f\n', num_test_episodes, mean(all_rewards));

% You could add more detailed plots and analysis here, for example,
% plotting the SOC of the battery or the output of the DGs over an episode.
