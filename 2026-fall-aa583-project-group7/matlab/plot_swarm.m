function plot_swarm(res, scn, outdir, tag, make_video)
%PLOT_SWARM  Save trajectory, V(t) and speed figures and an MP4 animation.
%
%   plot_swarm(res, scn, outdir, tag)         writes <outdir>/<tag>_*.png, <tag>.mp4 and <tag>_stacked.mp4 (with V(t))
%   plot_swarm(res, scn, outdir, tag, false)  skips the video
%
%   One colour per agent; the swarm centroid is black. The video is written
%   by default (frame stride keeps it under ~600 frames).

if nargin < 5, make_video = true; end
if ~exist(outdir, 'dir'), mkdir(outdir); end
n = scn.n;  K = numel(res.t);
col = lines(n);
Cen = squeeze(mean(res.P, 1))';                           % K x 2 centroid path
Tc = cell2mat(arrayfun(@(t) scn.target_c(t), res.t, 'UniformOutput', false));  % K x 2

% ---- trajectories ---------------------------------------------------------
f = new_figure([100 100 640 760]);  ax = axes(f);  hold(ax, 'on');
draw_scene(ax, scn, Tc(end,:));
for i = 1:n
    plot(ax, squeeze(res.P(i,1,:)), squeeze(res.P(i,2,:)), 'Color', col(i,:));
    plot(ax, res.P(i,1,1), res.P(i,2,1), 'o', 'Color', col(i,:), 'MarkerSize', 4);
end
plot(ax, Cen(:,1), Cen(:,2), 'k--', 'LineWidth', 1.2);
if size(unique(Tc, 'rows'), 1) > 1, plot(ax, Tc(:,1), Tc(:,2), 'r:'); end
axis(ax, 'equal'); grid(ax, 'on'); xlabel(ax, 'x'); ylabel(ax, 'y');
title(ax, sprintf('%s: trajectories (%s)', strrep(scn.name, '_', '\_'), res.reason));
exportgraphics(f, fullfile(outdir, [tag '_traj.png']), 'Resolution', 200);  close(f);

% ---- Lyapunov function ----------------------------------------------------
f = new_figure([100 100 640 400]);
semilogy(res.t, res.L, 'LineWidth', 1.5);  grid on;
xlabel('t');  ylabel('V');  title(sprintf('%s: Lyapunov function V', strrep(scn.name, '_', '\_')));
exportgraphics(f, fullfile(outdir, [tag '_V.png']), 'Resolution', 200);  close(f);

% ---- speeds ---------------------------------------------------------------
f = new_figure([100 100 640 400]);
plot(res.t, res.speed', 'LineWidth', 1);  grid on;
xlabel('t');  ylabel('speed');  title(sprintf('%s: agent speeds', strrep(scn.name, '_', '\_')));
exportgraphics(f, fullfile(outdir, [tag '_speed.png']), 'Resolution', 200);  close(f);

% ---- animation ------------------------------------------------------------
if make_video
    animate(res, scn, fullfile(outdir, [tag '.mp4']), col, Cen, Tc, false);          % swarm only
    animate(res, scn, fullfile(outdir, [tag '_stacked.mp4']), col, Cen, Tc, true);   % + V(t) below
end
end

function draw_scene(ax, scn, c)
th = linspace(0, 2*pi, 100);
fill(ax, c(1) + scn.target_r*cos(th), c(2) + scn.target_r*sin(th), [1 .85 .85], ...
     'EdgeColor', 'r', 'FaceAlpha', .5);
for k = 1:size(scn.obs, 1)
    fill(ax, scn.obs(k,1) + scn.obs(k,3)*cos(th), scn.obs(k,2) + scn.obs(k,3)*sin(th), ...
         [.6 .6 .6], 'EdgeColor', 'k');
end
end

function animate(res, scn, file, col, Cen, Tc, stacked)
n = scn.n;  K = numel(res.t);
stride = max(1, ceil(K / 600));
frames = [1:stride:K, K];

if stacked
    f = new_figure([100 100 640 960]);                     % swarm on top, V(t) below
    ax  = axes(f, 'Position', [0.12 0.37 0.83 0.58]);  hold(ax, 'on');
    axV = axes(f, 'Position', [0.12 0.07 0.83 0.20]);  hold(axV, 'on');
    semilogy(axV, res.t, res.L, 'Color', [.8 .8 .8]);  set(axV, 'YScale', 'log');   % full V(t), faint
    vline = semilogy(axV, NaN, NaN, 'b-', 'LineWidth', 1.8);                         % V so far
    vdot  = semilogy(axV, NaN, NaN, 'ro', 'MarkerFaceColor', 'r', 'MarkerSize', 5);
    xlim(axV, [0 res.t(end)]);  grid(axV, 'on');  xlabel(axV, 't');  ylabel(axV, 'V');
else
    f = new_figure([100 100 640 760]);  ax = axes(f);  hold(ax, 'on');
end
draw_scene(ax, scn, Tc(1,:));
tgt = findobj(ax, 'Type', 'patch');  tgt = tgt(end);        % first patch = target
px = res.P(:,1,:);  py = res.P(:,2,:);
xl = [min([px(:); Tc(:,1) - scn.target_r; scn.obs(:,1) - scn.obs(:,3)]), ...
      max([px(:); Tc(:,1) + scn.target_r; scn.obs(:,1) + scn.obs(:,3)])];
yl = [min([py(:); Tc(:,2) - scn.target_r; scn.obs(:,2) - scn.obs(:,3)]), ...
      max([py(:); Tc(:,2) + scn.target_r; scn.obs(:,2) + scn.obs(:,3)])];
axis(ax, 'equal');  pad = 5;
xlim(ax, xl + [-pad pad]);  ylim(ax, yl + [-pad pad]);
grid(ax, 'on');  xlabel(ax, 'x');  ylabel(ax, 'y');

trail = gobjects(n, 1);  body = gobjects(n, 1);  head = gobjects(n, 1);
for i = 1:n
    trail(i) = plot(ax, NaN, NaN, '-', 'Color', [col(i,:) 0.5]);
    body(i)  = rectangle(ax, 'Position', [0 0 1 1], 'Curvature', [1 1], ...
                         'EdgeColor', col(i,:), 'FaceColor', [col(i,:) 0.25]);
    if strcmp(scn.model, 'car'), head(i) = plot(ax, NaN, NaN, '-', 'Color', col(i,:), 'LineWidth', 1.5); end
end
cen = plot(ax, NaN, NaN, 'k--');
ttl = title(ax, '');

vw = VideoWriter(file, 'MPEG-4');  vw.FrameRate = 30;  open(vw);
th0 = linspace(0, 2*pi, 100);
for k = frames
    for i = 1:n
        p = squeeze(res.P(i,:,k));
        set(body(i), 'Position', [p(1) - scn.ra, p(2) - scn.ra, 2*scn.ra, 2*scn.ra]);
        set(trail(i), 'XData', squeeze(res.P(i,1,1:k)), 'YData', squeeze(res.P(i,2,1:k)));
        if strcmp(scn.model, 'car')                             % heading arrow
            set(head(i), 'XData', p(1) + [0 scn.ra*cos(res.th(i,k))], ...
                         'YData', p(2) + [0 scn.ra*sin(res.th(i,k))]);
        end
    end
    set(cen, 'XData', Cen(1:k,1), 'YData', Cen(1:k,2));
    set(tgt, 'XData', Tc(k,1) + scn.target_r*cos(th0), 'YData', Tc(k,2) + scn.target_r*sin(th0));
    set(ttl, 'String', sprintf('%s   t = %.1f   V = %.3g', strrep(scn.name, '_', '\_'), res.t(k), res.L(k)));
    if stacked
        set(vline, 'XData', res.t(1:k), 'YData', res.L(1:k));
        set(vdot, 'XData', res.t(k), 'YData', res.L(k));
    end
    drawnow;
    writeVideo(vw, getframe(f));
end
close(vw);  close(f);
end

function f = new_figure(pos)
% Hidden figure forced to the light theme with a white background (MATLAB's
% default theme can be dark), so PNGs and video frames are white.
f = figure('Visible', 'off', 'Position', pos, 'Color', 'w');
theme(f, 'light');
end
