function [pv_generation, prices, electricity_consumption] = load_data()
% LOAD_DATA Loads and preprocesses the data from the CSV files.
% This function replicates the logic of the _load_year_data method from
% the Python environment.

% Set up import options for reading the CSV files
opts = delimitedTextImportOptions('Delimiter', ';');

% Load PV data
% The path is relative to the script's location in 'matlab_version'
pv_table = readtable('../data/PV.csv', opts);
pv_data_str = pv_table.P_PV_;
pv_data_str = strrep(pv_data_str, ',', '.');
pv_generation = str2double(pv_data_str) * 100;

% Load Price data
price_table = readtable('../data/Prices.csv', opts);
price_data_str = price_table.Price;
price_data_str = strrep(price_data_str, ',', '.');
prices = str2double(price_data_str) / 10;
prices(prices <= 0.5) = 0.5;

% Load Electricity Consumption data
electricity_table = readtable('../data/H4.csv', opts);
electricity_data_str = electricity_table.Power;
electricity_data_str = strrep(electricity_data_str, ',', '.');
electricity_data_numeric = str2double(electricity_data_str);

% Aggregate from minutely to hourly and scale
num_hours = floor(length(electricity_data_numeric) / 60);
electricity_consumption = zeros(num_hours, 1);
for i = 1:num_hours
    start_idx = (i-1)*60 + 1;
    end_idx = i*60;
    electricity_consumption(i) = sum(electricity_data_numeric(start_idx:end_idx)) * 300;
end

end
