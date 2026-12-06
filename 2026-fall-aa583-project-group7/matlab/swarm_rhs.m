function [zdot, v, w] = swarm_rhs(t, z, scn)
%SWARM_RHS  ODE right-hand side for the point or car swarm.
%
%   State z (column):  point  z = [x; y]        (2n)
%                      car    z = [x; y; theta] (3n)
%
%   point: v = -mu f, w = -phi g, positions follow (v, w)         eqs (12), (18)
%   car:   steering laws (20) with kappa_i = vmax/(chi+|f|+|g|)   eqs (20), (23)
%          kinematics of the off-axis point (19)
%   Outside the Lyapunov domain the derivative is zero (the collision event
%   stops the run there).  Outputs v, w are the controls (n x 1).

n = scn.n;
P = [z(1:n), z(n+1:2*n)];
[~, F, G, ok] = lyap_fg(P, scn, scn.target_c(t));
if ~ok
    zdot = zeros(size(z));  v = zeros(n,1);  w = zeros(n,1);  return
end

if strcmp(scn.model, 'point')
    v = -scn.mu .* F;
    w = -scn.phi .* G;
    zdot = [v; w];
else
    th = z(2*n+1:3*n);  car = scn.car;
    kappa = car.vmax ./ (car.chi + abs(F) + abs(G));                % eq (23)
    v = -kappa .* (F.*cos(th) + G.*sin(th));                        % eq (20)
    w = (2*kappa/car.eta) .* (F.*sin(th) - G.*cos(th));
    zdot = [v.*cos(th) - (car.eta/2)*w.*sin(th); ...                % eq (19)
            v.*sin(th) + (car.eta/2)*w.*cos(th); ...
            w];
end
end
