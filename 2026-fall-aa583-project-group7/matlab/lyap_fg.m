function [L, F, G, ok] = lyap_fg(P, scn, c)
%LYAP_FG  Lyapunov function L and gradient components (f_i, g_i), eqs (9)-(11), (15)-(17).
%
%   [L, F, G, ok] = lyap_fg(P, scn, c)
%     P  n x 2 positions,  c  1 x 2 target centre (scn.target_c(t) for a moving target)
%     F, G  n x 1: f_i, g_i as printed in the paper, first term summed over all
%           agents (note 7.1). Exact derivatives of L for uniform gamma and
%           symmetric beta (note 7.2); beta, lambda, alpha are scalars here.
%     ok    false if any Q_ij <= 0 or W_ik <= 0 (outside the Lyapunov domain);
%           L, F, G are then NaN.
%
%   One formulation for every case: obstacles are rows of scn.obs = [x y r].
%   With scn.obs = zeros(0,3) every obstacle sum is over an empty dimension
%   and vanishes, so there is no obstacle / no-obstacle branch.

n = scn.n;  ra = scn.ra;
x = P(:,1);  y = P(:,2);
ox = scn.obs(:,1)';  oy = scn.obs(:,2)';  orad = scn.obs(:,3)';     % 1 x m

dX = x - x';  dY = y - y';                                          % n x n
Q  = 0.5 * (dX.^2 + dY.^2 - (2*ra)^2);                              % eq (8)
Q(1:n+1:end) = Inf;                                                 % i = j contributes 0
dXo = x - ox;  dYo = y - oy;                                        % n x m
W  = 0.5 * (dXo.^2 + dYo.^2 - (ra + orad).^2);                      % eq (14)

ok = all(Q(:) > 0) && all(W(:) > 0);
if ~ok, L = NaN; F = NaN(n,1); G = NaN(n,1); return; end

xc = mean(x);  yc = mean(y);
R = 0.5 * ((x - xc).^2 + (y - yc).^2);                              % eq (5)
T = 0.5 * ((xc - c(1))^2 + (yc - c(2))^2);                          % eq (7)

lam = scn.lambda;  beta = scn.beta;
bracket = scn.alpha/n + scn.gamma .* R + sum(beta ./ Q, 2) + sum(lam ./ W, 2);
L = T * sum(bracket);

pw = beta * T ./ Q.^2;                                              % pair weights
ow = lam  * T ./ W.^2;                                              % obstacle weights
F = sum((xc - c(1)) * bracket) / n + scn.gamma * T .* (x - xc) ...
    - 2 * sum(pw .* dX, 2) - sum(ow .* dXo, 2);
G = sum((yc - c(2)) * bracket) / n + scn.gamma * T .* (y - yc) ...
    - 2 * sum(pw .* dY, 2) - sum(ow .* dYo, 2);
end
