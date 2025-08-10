function actorNetwork = createActorNetwork(obsInfo, actInfo, netWidth)
% CREATEACTORNETWORK Creates the actor network for the DRL agent.
%
%   actorNetwork = createActorNetwork(obsInfo, actInfo, netWidth)
%
%   obsInfo: Information about the observation space.
%   actInfo: Information about the action space.
%   netWidth: Number of neurons in the hidden layers.

statePath = [
    featureInputLayer(obsInfo.Dimension(1), 'Normalization', 'none', 'Name', 'state')
    fullyConnectedLayer(netWidth, 'Name', 'fc1')
    reluLayer('Name', 'relu1')
    fullyConnectedLayer(netWidth, 'Name', 'fc2')
    reluLayer('Name', 'relu2')
    fullyConnectedLayer(netWidth, 'Name', 'fc3')
    reluLayer('Name', 'relu3')
    fullyConnectedLayer(actInfo.Dimension(1), 'Name', 'fc_out')
    tanhLayer('Name', 'tanh')
    ];

actorNetwork = dlnetwork(statePath);

end
