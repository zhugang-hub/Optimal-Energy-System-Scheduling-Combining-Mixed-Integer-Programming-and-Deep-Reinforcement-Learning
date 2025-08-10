classdef EnergySystemEnv < rl.env.MATLABEnvironment
    %ENERGYSYSTEMENV Energy System Scheduling custom environment.
    %   This environment replicates the Python 'ESSEnv' for use with the
    %   Reinforcement Learning Toolbox.

    properties
        % Environment parameters
        battery_parameters
        dg_parameters

        % Data
        PV_Generation
        Prices
        Electricity_Consumption

        % Simulation state
        month
        day
        current_time

        % Component states
        battery_soc
        dg1_output
        dg2_output
        dg3_output

        % Normalization constants
        Length_max = 24;
        Price_max
        Netload_max
        SOC_max
        DG1_max
        DG2_max
        DG3_max

        % Environment configuration
        episode_length = 24;
        penalty_coefficient = 20;
        sell_coefficient = 0.5;
        grid_exchange_ability = 30;

        % Flag to control train/test days
        TRAIN = true;
    end

    properties(Access = protected)
        % For compatibility with MATLAB RL framework
        IsDone = false;
    end

    properties(Constant)
        MONTHS_LEN = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    end

    methods
        % Constructor
        function obj = EnergySystemEnv()
            % Load data and parameters
            [obj.PV_Generation, obj.Prices, obj.Electricity_Consumption] = load_data();
            [obj.battery_parameters, obj.dg_parameters] = load_parameters();

            % Initialize normalization constants
            obj.Price_max = max(obj.Prices);
            obj.Netload_max = max(obj.Electricity_Consumption);
            obj.SOC_max = obj.battery_parameters.max_soc;
            obj.DG1_max = obj.dg_parameters.gen_1.power_output_max;
            obj.DG2_max = obj.dg_parameters.gen_2.power_output_max;
            obj.DG3_max = obj.dg_parameters.gen_3.power_output_max;

            % Define observation and action spaces
            ObservationInfo = rlNumericSpec([7 1]);
            ObservationInfo.Name = 'Energy System State';
            ObservationInfo.Description = 'time, price, soc, net_load, dg1, dg2, dg3';

            ActionInfo = rlNumericSpec([4 1], 'LowerLimit', -1, 'UpperLimit', 1);
            ActionInfo.Name = 'Component Actions';
            ActionInfo.Description = 'battery, dg1, dg2, dg3';

            % Call superclass constructor
            obj = obj@rl.env.MATLABEnvironment(ObservationInfo, ActionInfo);
        end

        % Reset method
        function InitialObservation = reset(obj)
            % Select random day for episode
            obj.month = randi(12);
            if obj.TRAIN
                obj.day = randi(20);
            else
                obj.day = randi([21, obj.MONTHS_LEN(obj.month)]);
            end

            obj.current_time = 0;

            % Reset component states
            obj.battery_soc = rand() * (obj.battery_parameters.max_soc - obj.battery_parameters.min_soc) + obj.battery_parameters.min_soc;
            obj.dg1_output = 0;
            obj.dg2_output = 0;
            obj.dg3_output = 0;

            obj.IsDone = false;

            InitialObservation = obj.build_state();
        end

        % Step method
        function [NextObservation, Reward, IsDone, LoggedSignals] = step(obj, Action)
            LoggedSignals = [];

            % 1. Get current state values before update
            current_obs_unnormalized = obj.get_unnormalized_state();

            % 2. Update component states based on action
            % Action: [battery_action, dg1_action, dg2_action, dg3_action]

            % Update Battery
            battery_energy_change = Action(1) * obj.battery_parameters.max_charge;
            new_soc_energy = obj.battery_soc * obj.battery_parameters.capacity + battery_energy_change;
            new_soc = new_soc_energy / obj.battery_parameters.capacity;
            obj.battery_soc = max(obj.battery_parameters.min_soc, min(obj.battery_parameters.max_soc, new_soc));
            actual_battery_energy_change = (obj.battery_soc - current_obs_unnormalized.soc) * obj.battery_parameters.capacity;

            % Update DGs
            obj.dg1_output = obj.update_dg(Action(2), obj.dg1_output, obj.dg_parameters.gen_1);
            obj.dg2_output = obj.update_dg(Action(3), obj.dg2_output, obj.dg_parameters.gen_2);
            obj.dg3_output = obj.update_dg(Action(4), obj.dg3_output, obj.dg_parameters.gen_3);

            % 3. Calculate power balance and costs
            total_production = obj.dg1_output + obj.dg2_output + obj.dg3_output - actual_battery_energy_change;
            netload = current_obs_unnormalized.net_load;
            price = current_obs_unnormalized.price;

            unbalance = total_production - netload;

            sell_benefit = 0;
            buy_cost = 0;
            excess_penalty = 0;
            deficient_penalty = 0;

            if unbalance >= 0 % Excess production
                if unbalance <= obj.grid_exchange_ability
                    sell_benefit = (price * unbalance) * obj.sell_coefficient;
                else
                    sell_benefit = (price * obj.grid_exchange_ability) * obj.sell_coefficient;
                    excess = unbalance - obj.grid_exchange_ability;
                    excess_penalty = excess * obj.penalty_coefficient;
                end
            else % Deficient production
                if abs(unbalance) <= obj.grid_exchange_ability
                    buy_cost = price * abs(unbalance);
                else
                    buy_cost = price * obj.grid_exchange_ability;
                    shedding = abs(unbalance) - obj.grid_exchange_ability;
                    deficient_penalty = shedding * obj.penalty_coefficient;
                end
            end

            % Calculate component costs
            battery_cost = (actual_battery_energy_change^2) * obj.battery_parameters.degradation;
            dg1_cost = obj.get_dg_cost(obj.dg1_output, obj.dg_parameters.gen_1);
            dg2_cost = obj.get_dg_cost(obj.dg2_output, obj.dg_parameters.gen_2);
            dg3_cost = obj.get_dg_cost(obj.dg3_output, obj.dg_parameters.gen_3);

            total_cost = battery_cost + dg1_cost + dg2_cost + dg3_cost + buy_cost + excess_penalty + deficient_penalty - sell_benefit;

            % 4. Calculate reward (negative cost, scaled)
            Reward = -total_cost / 2e3;

            % 5. Update time and check for termination
            obj.current_time = obj.current_time + 1;
            IsDone = (obj.current_time >= obj.episode_length);
            obj.IsDone = IsDone;

            % 6. Build next state observation
            NextObservation = obj.build_state();
        end
    end

    methods (Access = private)
        % Helper to build the normalized state vector
        function state = build_state(obj)
            unnormalized_state = obj.get_unnormalized_state();

            % Normalize state components
            time_norm = (obj.current_time) / (obj.Length_max - 1);
            price_norm = unnormalized_state.price / obj.Price_max;
            soc_norm = obj.battery_soc / obj.SOC_max;
            netload_norm = unnormalized_state.net_load / obj.Netload_max;
            dg1_norm = obj.dg1_output / obj.DG1_max;
            dg2_norm = obj.dg2_output / obj.DG2_max;
            dg3_norm = obj.dg3_output / obj.DG3_max;

            state = [time_norm; price_norm; soc_norm; netload_norm; dg1_norm; dg2_norm; dg3_norm];
            state = single(state); % Ensure data type is single/float
        end

        % Helper to get unnormalized state values for current time step
        function unnormalized_state = get_unnormalized_state(obj)
            data_idx = (sum(obj.MONTHS_LEN(1:obj.month-1)) + obj.day-1)*24 + obj.current_time + 1;

            unnormalized_state.price = obj.Prices(data_idx);
            pv = obj.PV_Generation(data_idx);
            demand = obj.Electricity_Consumption(data_idx);
            unnormalized_state.net_load = demand - pv;
            unnormalized_state.soc = obj.battery_soc;
        end

        % Helper to update DG output
        function output = update_dg(~, action, current_output, params)
            output_change = action * params.ramping_up;
            output = current_output + output_change;
            if output > 0
                output = max(params.power_output_min, min(params.power_output_max, output));
            else
                output = 0;
            end
        end

        % Helper to calculate DG cost
        function cost = get_dg_cost(~, output, params)
            if output <= 0
                cost = 0;
            else
                cost = (params.a * output^2 + params.b * output + params.c);
            end
        end
    end
end
