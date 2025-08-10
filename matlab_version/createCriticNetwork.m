function criticNetwork = createCriticNetwork(obsInfo, actInfo, netWidth)
% CREATECRITICNETWORK Creates a critic network for the DRL agent.
%
%   criticNetwork = createCriticNetwork(obsInfo, actInfo, netWidth)
%
%   obsInfo: Information about the observation space.
%   actInfo: Information about the action space.
%   netWidth: Number of neurons in the hidden layers.

% Define the network path for the observation input
statePath = [
    featureInputLayer(obsInfo.Dimension(1), 'Normalization', 'none', 'Name', 'state')
    fullyConnectedLayer(round(netWidth/2), 'Name', 'fc_state')
    ];

% Define the network path for the action input
actionPath = [
    featureInputLayer(actInfo.Dimension(1), 'Normalization', 'none', 'Name', 'action')
    fullyConnectedLayer(round(netWidth/2), 'Name', 'fc_action')
    ];

% Define the common path that processes the concatenated state and action
commonPath = [
    concatenationLayer(1, 2, 'Name', 'concat')
    reluLayer('Name', 'relu_concat')
    fullyConnectedLayer(netWidth, 'Name', 'fc1')
    reluLayer('Name', 'relu1')
    fullyConnectedLayer(netWidth, 'Name', 'fc2')
    reluLayer('Name', 'relu2')
    fullyConnectedLayer(1, 'Name', 'fc_out')
    ];

% Create the dlnetwork object.
net = dlnetwork();
net = addLayers(net, statePath);
net = addLayers(net, actionPath);
net = addLayers(net, commonPath);

% Connect the layers.
net = connectLayers(net, 'fc_state', 'concat/in1');
net = connectLayers(net, 'fc_action', 'concat/in2');

criticNetwork = net;
end
