function res = run_swarm(scn, dt)
%RUN_SWARM  Integrate a scenario with ode15s and post-process.
%
%   res = run_swarm(scn, dt)    dt = output spacing (default 0.1)
%
%   res fields: t (K x 1), P (n x 2 x K), th (n x K, car only), L (K x 1),
%               speed (n x K), reason ('arrival'|'collision'|'time'),
%               t_stop, metrics (struct)
%   ode15s because the car dynamics are stiff (Python prototype: BDF).
%   Events (terminal): centroid reaches target disk; disks touch (agent-agent
%   or agent-obstacle).

if nargin < 2, dt = 0.1; end
n = scn.n;
if strcmp(scn.model, 'point')
    z0 = [scn.P0(:,1); scn.P0(:,2)];
else
    z0 = [scn.P0(:,1); scn.P0(:,2); scn.th0];
end

opts = odeset('RelTol', 1e-6, 'AbsTol', 1e-8, 'MaxStep', 1, ...
              'Events', @(t, z) events(t, z, scn));
[t, Z, te, ~, ie] = ode15s(@(t, z) swarm_rhs(t, z, scn), 0:dt:scn.t_final, z0, opts);

K = numel(t);
res.t = t;  res.t_stop = t(end);
res.P = zeros(n, 2, K);  res.L = zeros(K, 1);  res.speed = zeros(n, K);
if strcmp(scn.model, 'car'), res.th = Z(:, 2*n+1:3*n)'; else, res.th = []; end
for k = 1:K
    z = Z(k, :)';
    P = [z(1:n), z(n+1:2*n)];
    res.P(:,:,k) = P;
    L = lyap_fg(P, scn, scn.target_c(t(k)));
    res.L(k) = L;
    [~, v, w] = swarm_rhs(t(k), z, scn);
    if strcmp(scn.model, 'point'), res.speed(:,k) = hypot(v, w);   % |(v,w)|
    else, res.speed(:,k) = abs(v); end
end

if isempty(ie), res.reason = 'time';
elseif ie(end) == 1, res.reason = 'arrival';
else, res.reason = 'collision'; end
if ~isempty(te), res.t_stop = te(end); end

% ---- metrics
m.min_agent_dist = Inf;
for k = 1:K
    P = res.P(:,:,k);
    d = hypot(P(:,1) - P(:,1)', P(:,2) - P(:,2)');
    d(1:n+1:end) = Inf;
    m.min_agent_dist = min(m.min_agent_dist, min(d(:)));
end
if isempty(scn.obs), m.min_obstacle_clearance = NaN;
else
    m.min_obstacle_clearance = Inf;
    for k = 1:K
        P = res.P(:,:,k);
        d = hypot(P(:,1) - scn.obs(:,1)', P(:,2) - scn.obs(:,2)') - (scn.obs(:,3)' + scn.ra);
        m.min_obstacle_clearance = min(m.min_obstacle_clearance, min(d(:)));
    end
end
cend = mean(res.P(:,:,end), 1);
m.final_centroid_error = norm(cend - scn.target_c(t(end)));
if strcmp(res.reason, 'arrival'), m.arrival_time = res.t_stop; else, m.arrival_time = NaN; end
m.max_speed = max(res.speed(:));
m.L_nonincreasing = all(diff(res.L) <= 1e-6 * abs(res.L(1)));
res.metrics = m;
end

function [value, isterminal, direction] = events(t, z, scn)
n = scn.n;  P = [z(1:n), z(n+1:2*n)];
% 1) arrival: centroid-to-target-disk gap crosses zero going down
gap_target = norm(mean(P, 1) - scn.target_c(t)) - scn.target_r;
% 2) collision: smallest disk gap (agent-agent, agent-obstacle) crosses zero
d = hypot(P(:,1) - P(:,1)', P(:,2) - P(:,2)') - 2*scn.ra;
d(1:n+1:end) = Inf;
gap = min(d(:));
if ~isempty(scn.obs)
    do = hypot(P(:,1) - scn.obs(:,1)', P(:,2) - scn.obs(:,2)') - (scn.obs(:,3)' + scn.ra);
    gap = min(gap, min(do(:)));
end
if scn.stop_on_arrival, gap_target_ev = gap_target; else, gap_target_ev = 1; end
value = [gap_target_ev; gap];
isterminal = [1; 1];
direction = [-1; -1];
end
