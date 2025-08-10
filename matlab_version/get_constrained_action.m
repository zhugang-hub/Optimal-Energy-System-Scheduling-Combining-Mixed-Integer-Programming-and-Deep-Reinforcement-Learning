function best_action = get_constrained_action(critic, current_state, env)
% GET_CONSTRAINED_ACTION Finds the optimal action by solving a MIP.
%   This function embeds the critic neural network and the system's
%   operational constraints into a Mixed-Integer Programming problem to find
%   the action that maximizes the Q-value while being physically feasible.
%
%   Inputs:
%   - critic: The trained rlCritic object.
%   - current_state: The current normalized state vector from the environment.
%   - env: The environment object to access system parameters.
%
%   Output:
%   - best_action: The optimal, feasible action vector.

% 1. Setup and Parameter Extraction
% ---------------------------------
disp('Formulating and solving MIP for constrained action...');

critic_net = getModel(critic);
layers = critic_net.Layers;
net_params = critic_net.Learnables;

prob = optimproblem('ObjectiveSense', 'maximize');

% 2. Define Decision Variables
% --------------------------
action_vars = optimvar('action', 4, 'LowerBound', -1, 'UpperBound', 1);

% We need variables for the output of each layer
layer_outputs = cell(numel(layers), 1);
% And binary variables for each ReLU
relu_binary_vars = cell(numel(layers), 1);

% Estimate bounds for Big-M formulation (can be improved with interval arithmetic)
M = 1000;

% 3. Build MIP Constraints for the Neural Network
% -----------------------------------------------
% The input to the network is the output of the previous layer
current_layer_input = [];

for i = 1:numel(layers)
    layer = layers(i);
    layer_name = layer.Name;

    switch class(layer)
        case 'nnet.cnn.layer.FeatureInputLayer'
            if strcmp(layer_name, 'state')
                % State is a constant input
                layer_outputs{i} = current_state;
            else % action
                % Action is a decision variable
                layer_outputs{i} = action_vars;
            end

        case 'nnet.cnn.layer.FullyConnectedLayer'
            W = net_params.Value{net_params.Layer == layer_name & net_params.Parameter == 'Weights'};
            b = net_params.Value{net_params.Layer == layer_name & net_params.Parameter == 'Bias'};

            input_size = size(W, 2);
            output_size = size(W, 1);

            % Create variables for this layer's output
            layer_outputs{i} = optimvar(layer_name, output_size);

            % Add constraint: y = W*x + b
            prob.Constraints.(strcat('fc_', layer_name)) = ...
                layer_outputs{i} == W * current_layer_input + b;

        case 'nnet.cnn.layer.ConcatenationLayer'
            % Find the layers that connect to this concat layer
            input_layer_indices = find(strcmp(critic_net.Connections.Destination, layer.Name));

            input1_name = critic_net.Connections.Source{input_layer_indices(1)};
            input2_name = critic_net.Connections.Source{input_layer_indices(2)};

            % Find the outputs of those layers
            idx1 = find(strcmp({layers.Name}, input1_name));
            idx2 = find(strcmp({layers.Name}, input2_name));

            input1 = layer_outputs{idx1};
            input2 = layer_outputs{idx2};

            layer_outputs{i} = [input1; input2];

        case 'nnet.cnn.layer.ReLULayer'
            input_size = size(current_layer_input, 1);

            % Output of ReLU
            layer_outputs{i} = optimvar(layer_name, input_size);
            % Binary variables for Big-M
            relu_binary_vars{i} = optimvar(strcat('z_', layer_name), input_size, 'Type', 'integer', 'LowerBound', 0, 'UpperBound', 1);

            y = layer_outputs{i};
            x = current_layer_input;
            z = relu_binary_vars{i};

            % Add Big-M constraints: y = max(0, x)
            prob.Constraints.(strcat('relu_ge_x_', layer_name)) = y >= x;
            prob.Constraints.(strcat('relu_ge_0_', layer_name)) = y >= 0;
            prob.Constraints.(strcat('relu_le_x_', layer_name)) = y <= x + M * z;
            prob.Constraints.(strcat('relu_le_M_', layer_name)) = y <= M * (1 - z);
    end

    % The output of this layer is the input to the next
    current_layer_input = layer_outputs{i};
end

% 4. Set the Objective Function
% -----------------------------
% The objective is to maximize the final output of the critic network
prob.Objective = layer_outputs{end};


% 5. Add Operational Constraints
% ------------------------------
% These constraints link the normalized action variables to physical limits.

% Un-normalize state values needed for constraints
netload = current_state(4) * env.Netload_max;
dg1_last_output = current_state(5) * env.DG1_max;
dg2_last_output = current_state(6) * env.DG2_max;
dg3_last_output = current_state(7) * env.DG3_max;

% Battery power (action(1) is for battery)
% Positive action = charge = power sink
battery_power = action_vars(1) * env.battery_parameters.max_charge;

% DG power (actions 2, 3, 4 are for DGs)
% New output = last output + change from action
dg1_power = dg1_last_output + action_vars(2) * env.dg_parameters.gen_1.ramping_up;
dg2_power = dg2_last_output + action_vars(3) * env.dg_parameters.gen_2.ramping_up;
dg3_power = dg3_last_output + action_vars(4) * env.dg_parameters.gen_3.ramping_up;

% Total production
total_production = dg1_power + dg2_power + dg3_power - battery_power;

% Power balance constraints
prob.Constraints.power_balance_upper = ...
    total_production - netload <= env.grid_exchange_ability;

prob.Constraints.power_balance_lower = ...
    total_production - netload >= -env.grid_exchange_ability;

% Add generator output limits (min/max power)
prob.Constraints.dg1_max_power = dg1_power <= env.DG1_max;
prob.Constraints.dg1_min_power = dg1_power >= 0;
prob.Constraints.dg2_max_power = dg2_power <= env.DG2_max;
prob.Constraints.dg2_min_power = dg2_power >= 0;
prob.Constraints.dg3_max_power = dg3_power <= env.DG3_max;
prob.Constraints.dg3_min_power = dg3_power >= 0;

% 6. Solve the MIP
% ----------------
options = optimoptions('intlinprog', 'Display', 'off');
sol = solve(prob, 'Options', options);

% 7. Return the Best Action
% -------------------------
if ~isempty(sol.action)
    best_action = sol.action;
    disp('MIP solved successfully.');
else
    disp('MIP failed to find a solution. Returning a zero action.');
    best_action = zeros(4,1);
end

end
