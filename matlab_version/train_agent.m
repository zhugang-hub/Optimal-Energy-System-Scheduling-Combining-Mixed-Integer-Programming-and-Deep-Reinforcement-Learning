% --- Main Training Script for the MIP-DQN Agent ---

% Clear workspace and command window
clear; clc; close all;

% Add current folder to path to access other scripts
% This assumes you are running this script from the 'matlab_version' directory
% or the directory is on the MATLAB path.

% 1. Create the Environment
env = EnergySystemEnv();

% Get observation and action info
obsInfo = getObservationInfo(env);
actInfo = getActionInfo(env);

% Set random seed for reproducibility
rng(1234);

% 2. Create the DRL Agent (TD3)
netWidth = 64; % from Python Arguments class

% Create Actor Network
actorNetwork = createActorNetwork(obsInfo, actInfo, netWidth);

% Create Critic Networks
criticNetwork1 = createCriticNetwork(obsInfo, actInfo, netWidth);
criticNetwork2 = createCriticNetwork(obsInfo, actInfo, netWidth);

% To inspect the networks, uncomment the following lines:
% plot(actorNetwork);
% plot(criticNetwork1);

% Create rlActor and rlCritic objects
actor = rlActor(actorNetwork, obsInfo, actInfo);

critic1 = rlCritic(criticNetwork1, obsInfo, actInfo, ...
    'ActionInputNames', 'action', 'StateInputNames', 'state');

critic2 = rlCritic(criticNetwork2, obsInfo, actInfo, ...
    'ActionInputNames', 'action', 'StateInputNames', 'state');

% Create TD3 Agent
agent = rlTD3Agent(actor, [critic1, critic2]);

% 3. Configure Agent Options
% Match hyperparameters from the Python implementation
agent.AgentOptions.DiscountFactor = 0.995;
agent.AgentOptions.TargetSmoothFactor = 1e-2; % soft_update_tau
agent.AgentOptions.ExperienceBufferLength = 50000; % max_memo
agent.AgentOptions.MiniBatchSize = 256; % batch_size

% Set optimizer options
agent.AgentOptions.CriticOptimizerOptions.LearnRate = 1e-4;
agent.AgentOptions.CriticOptimizerOptions.GradientThreshold = 1;
agent.AgentOptions.ActorOptimizerOptions.LearnRate = 1e-4;
agent.AgentOptions.ActorOptimizerOptions.GradientThreshold = 1;

% 4. Configure Training Options
trainingOptions = rlTrainingOptions(...
    'MaxEpisodes', 3000, ...
    'MaxStepsPerEpisode', env.episode_length, ...
    'ScoreAveragingWindowLength', 10, ...
    'Verbose', true, ...
    'Plots', 'training-progress', ...
    'StopTrainingCriteria', 'AverageReward', ...
    'StopTrainingValue', -10); % Set a reasonable target reward to stop

% 5. Train the Agent
% Note: Training will take a significant amount of time.
% For a quick test, you could reduce 'MaxEpisodes'.
trainingStats = train(agent, env, trainingOptions);

% 6. Save the trained agent
save('matlab_version/trained_agent.mat', 'agent', 'trainingStats');

disp('Training complete and agent saved to matlab_version/trained_agent.mat');
