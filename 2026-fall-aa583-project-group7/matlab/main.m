% MAIN  Run the five swarm scenarios, save figures and MP4 videos to ../results/matlab.
%   From the repo root:  ./run_matlab.sh        (or  matlab -batch "run('matlab/main.m')")
%   Set the variable `scenarios` beforehand to run a subset.

here = fileparts(mfilename('fullpath'));
addpath(here);
outdir = fullfile(here, '..', 'results', 'matlab');
if ~exist('scenarios', 'var')
    scenarios = {'point', 'point_obs', 'point_moving', 'car', 'car_obs'};
end

% Python reference (data/golden.mat) for the four paper examples.
G = load(fullfile(here, 'data', 'golden.mat'));
ref = struct('point', G.ex5_1, 'point_obs', G.ex5_3, 'car_obs', G.ex7_1, 'ex5_2', G.ex5_2);

for s = 1:numel(scenarios)
    name = scenarios{s};
    scn = swarm_scenarios(name);

    % parity check of L, F, G at t = 0 against Python (same scenario as golden data)
    if isfield(ref, name)
        [L0, F0, G0] = lyap_fg(scn.P0, scn, scn.target_c(0));
        assert(abs(L0 - ref.(name).L0) < 1e-9 * ref.(name).L0, '%s: L0 mismatch', name);
        assert(max(abs(F0 - ref.(name).F0(:))) < 1e-9 * max(abs(ref.(name).F0)), '%s: F mismatch', name);
        assert(max(abs(G0 - ref.(name).G0(:))) < 1e-9 * max(abs(ref.(name).G0)), '%s: G mismatch', name);
    end

    tic;  res = run_swarm(scn);  el = toc;
    m = res.metrics;
    fprintf('%-13s n=%2d  %-9s t_stop=%6.2f  min_dist=%5.2f  min_obs_clear=%5.2f  max_speed=%7.2f  L_nonincr=%d  (%.1fs)\n', ...
        name, scn.n, res.reason, res.t_stop, m.min_agent_dist, m.min_obstacle_clearance, ...
        m.max_speed, m.L_nonincreasing, el);
    if isfield(ref, name) && strcmp(res.reason, 'arrival')
        fprintf('              Python arrival (target r=10) %.2f; MATLAB (target r=ra) %.2f\n', ref.(name).arrival_time, m.arrival_time);
    end

    plot_swarm(res, scn, outdir, name);          % PNGs + MP4 (video on by default)
end
