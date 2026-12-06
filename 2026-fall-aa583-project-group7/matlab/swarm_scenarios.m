function scn = swarm_scenarios(name)
%SWARM_SCENARIOS  Scenario definitions (Kumar, Vanualailai & Sharma, CCA 2015).
%
%   scn = swarm_scenarios(name), name one of
%     'point'         1) point model, no obstacles          (Ex 5.1)
%     'point_obs'     2) point model with obstacles         (Ex 5.3)
%     'point_moving'  3) point model, no obstacles, moving target (scenario only)
%     'car'           4) car model, no obstacles            (Ex 7.1 minus obstacles)
%     'car_obs'       5) car model with obstacles           (Ex 7.1)
%     'ex5_2'         extra: 20 point agents, random mu     (Ex 5.2)
%
%   Initial positions/headings are loaded from data/golden.mat (exported from
%   the Python prototype) because MATLAB cannot reproduce NumPy's RNG.
%   No obstacles <=> scn.obs = zeros(0,3); the Lyapunov code needs no branch.
%
%   Fields: name model('point'|'car') n ra  target_c(@(t)->[x y]) target_r
%           obs(m x 3 [x y r])  alpha gamma beta lambda mu phi (n x 1 or scalar)
%           car(l eta vmax chi)  P0(n x 2) th0(n x 1)  t_final  stop_on_arrival

G = load(fullfile(fileparts(mfilename('fullpath')), 'data', 'golden.mat'));

% ---- defaults (paper: alpha = 1, gamma_i = 1, beta = 50, lambda = 100, mu = phi = 0.001)
scn = struct('name', name, 'model', 'point', 'ra', 1, 'target_r', 10, ...
    'obs', zeros(0, 3), 'alpha', 1, 'beta', 50, 'lambda', 100, ...
    'car', [], 't_final', 300, 'stop_on_arrival', true);

obs53 = [19 78 4.5; 49 79 4.5; 71 70 4.5; 97 83 4.5];            % Fig. 4
obs71 = [23 56 4.5; 45 59 4.5; 47 53 4.5; 57 68 4.5; ...         % Fig. 7
         74 77 4.5; 77 71 4.5; 85 40 4.5; 60 28 4.5];
car71 = struct('l', 1, 'eta', 2, 'vmax', 1.8, 'chi', 1);          % rv = ra = 1.25

switch name
    case 'point'
        g = G.ex5_1;  c = [72 120];
    case 'point_obs'
        g = G.ex5_3;  c = [47 120];  scn.obs = obs53;
    case 'point_moving'
        % Target drifts right at 0.3/s from the Ex 5.1 target. Controller is the
        % static-target law evaluated at the current target (no feed-forward yet).
        g = G.ex5_1;  c0 = [72 120];  vel = [0.3 0];
        c = @(t) c0 + vel * t;
        scn.stop_on_arrival = false;  scn.t_final = 120;
    case 'car'
        g = G.ex7_1;  c = [76 117];  scn.model = 'car';  scn.car = car71;  scn.ra = 1.25;
    case 'car_obs'
        g = G.ex7_1;  c = [76 117];  scn.model = 'car';  scn.car = car71;  scn.ra = 1.25;
        scn.obs = obs71;
    case 'ex5_2'
        g = G.ex5_2;  c = [79 120];  scn.beta = 10;
    otherwise
        error('swarm_scenarios:unknown', 'Unknown scenario "%s".', name);
end

if isa(c, 'function_handle'), scn.target_c = c;         % moving target
else, c0 = c; scn.target_c = @(t) c0; end               % fixed target
scn.P0  = g.P0;
scn.th0 = g.th0(:);
scn.n   = size(g.P0, 1);
scn.gamma = ones(scn.n, 1);
scn.target_r = scn.ra;                                   % arrival disk = one agent radius
scn.mu  = g.mu(:);
scn.phi = g.mu(:);                                       % paper: phi_i = mu_i
end
