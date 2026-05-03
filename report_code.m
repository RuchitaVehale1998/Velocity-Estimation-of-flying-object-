% =========================================================================
% Moving Object Detection, Scale Estimation & Velocity Measurement
% Using Image Processing and Computer Vision Techniques
%
% USAGE:
%   1. Place your input video as 'input_video.mp4' in the same directory.
%   2. Run each section (%% block) sequentially in MATLAB.
%   3. Adjust ROI_RECT and HIGH_INTENSITY_MODE in the Global Parameters
%      block below before running.
%
% REQUIRED TOOLBOXES:
%   - Image Processing Toolbox
%   - Computer Vision Toolbox
% =========================================================================

%% GLOBAL PARAMETERS — set once, used across all sections
% ROI rectangle: [x, y, width, height] in pixels.
% Set to [] to use the default ROI from segmentImage.m.
ROI_RECT = [];

% Set to true when the scene contains high-intensity light sources
% (e.g. exhaust plumes, muzzle flash, strong point sources).
% Enables CLAHE tone compression and morphological bright-spot isolation.
HIGH_INTENSITY_MODE = true;

%% SECTION 1: Cut Video — Extract Working Frames
clc;
clear all;
% Reload global parameters after clear all
ROI_RECT            = [];
HIGH_INTENSITY_MODE = true;

v = VideoReader('input_video.mp4');

cutVideo = VideoWriter('cut_video.avi');
cutVideo.FrameRate = v.FrameRate;
open(cutVideo);
for k = 50:250
    vidFrames = read(v, k);
    writeVideo(cutVideo, vidFrames);
end
close(cutVideo)

%% SECTION 2: Object Width Estimation via Edge Detection
clc;
clear all;
close all;
warning off;
ROI_RECT            = [];
HIGH_INTENSITY_MODE = true;

object = VideoReader('input_video.mp4');
RGB = read(object, 80);
figure, imshow(RGB)
title('Reference Frame');
impixelinfo

Reference_length = 25;      % Known reference length in mm

% Dynamic ROI segmentation — pass ROI_RECT so the function works at any resolution
[BW, maskedImage] = segmentImage(RGB, ROI_RECT);
figure, imshow(maskedImage);
frame = maskedImage;

% Convert to grayscale
GR = rgb2gray(frame);

% --- High-intensity light preprocessing ---
% Suppresses bloom and saturation from bright sources (exhaust plume, flare)
% before edge detection, so edges of the object body remain detectable.
if HIGH_INTENSITY_MODE
    % CLAHE: compresses local contrast so saturated regions don't dominate
    GR = adapthisteq(GR, 'ClipLimit', 0.02, 'NumTiles', [8 8]);

    % White top-hat: isolates small bright objects against a darker background.
    % The disk SE size (~15px) should be slightly smaller than the bright source.
    GR_tophat = imtophat(GR, strel('disk', 15));

    % Suppress the isolated bright peak back into the CLAHE image so the
    % surrounding structure (edges) is preserved but the saturated core is dimmed
    GR = GR - GR_tophat;
end
figure, imshow(GR), title('Preprocessed Grayscale')

% Adaptive Canny — threshold derived from gradient magnitude distribution
% (Otsu-based auto-detection, then relaxed by 0.5x to retain weak edges)
[~, autoThresh] = edge(GR, 'canny');
fe = edge(GR, 'canny', autoThresh * 0.5);
figure, imshow(fe)

% Remove small noise blobs
BW3 = bwareaopen(fe, 150);
figure, imshow(BW3);

% Keep only the N largest connected components
BW5 = bwareafilt(BW3, 20);
figure, imshow(BW5)

% Convert binary image to double for column-sum analysis
zr = double(BW5);

% Find columns with significant edge density
f = sum(zr, 1);
f1 = f > 20;

[row, col] = find(f1);
c = unique(col);

% Find gaps between detected edge columns (object boundaries)
d = diff(reshape(c, 1, []));
dist = d(d >= 2);

if isempty(dist)
    warning('No valid gap found between edge columns. Check threshold or segmentation.');
else
    Value1 = dist(dist <= 10);
    Value2 = dist(dist > 10);

    if ~isempty(Value1) && ~isempty(Value2)
        M1 = mode(Value1);
        M2 = mode(Value2);
        S1 = M1 + M2
    else
        warning('Insufficient gap values to compute object width.');
    end
end

%% SECTION 3: Pixel-to-Real-World Conversion Factor
clc;
clear all;
close all;
warning off;
ROI_RECT            = [];
HIGH_INTENSITY_MODE = true;

object = VideoReader('input_video.mp4');
RGB2 = read(object, 170);

% --- Calibration parameters (update for your setup) ---
Object_len_mm = 63;     % Known real-world object length in mm
depth = 0.03;           % Object depth offset from reference plane (metres)
S1 = 81;                % Estimated object width in pixels (from Section 2)
% -------------------------------------------------------

% Manually select two endpoints of the known object in the frame
[~, maskedRGB2] = segmentImage(RGB2, ROI_RECT);
figure, imshow(maskedRGB2)
hold on;
[x, y, ~] = ginput(2);
hold off;

len_pixel = abs(diff(x));

% Similar triangle geometry for depth-corrected scale
Height = 0.15 + depth;
Base2 = (Object_len_mm * Height) / 0.15;
Change_inActual_len_mm = Base2 - Object_len_mm;
Change_Pixel = (len_pixel * Change_inActual_len_mm) / Base2;
Conversion_factor = Change_inActual_len_mm / Change_Pixel

%% SECTION 4: Moving Object Detection and Velocity Estimation
%  Uses: GMM background subtraction + Kalman filter (per track) +
%        Hungarian algorithm (assignDetectionsToTracks) for multi-object
clc;
clear;
ROI_RECT            = [];
HIGH_INTENSITY_MODE = true;

vidReader = VideoReader('cut_video.avi');

% --- Parameters (update for your setup) ---
Scale           = 0.5771;   % mm/pixel — output of Section 3
costThreshold   = 50;       % Max pixel distance to link detection to track
maxMissedFrames = 5;        % Frames a track can go unmatched before deletion
% ------------------------------------------

frameRate = vidReader.FrameRate;

% Background subtraction — Gaussian Mixture Model (GMM)
% InitialVariance is set higher (50^2) than default when HIGH_INTENSITY_MODE
% is on, so the GMM can model large per-pixel variance caused by exhaust
% bloom and specular reflections without classifying them as foreground.
if HIGH_INTENSITY_MODE
    initVar = 50^2;
else
    initVar = 20^2;
end
detector = vision.ForegroundDetector( ...
    'NumTrainingFrames', 10, ...
    'MinimumBackgroundRatio', 0.7, ...
    'InitialVariance', initVar);

% Blob analysis for bounding boxes
Blob = vision.BlobAnalysis( ...
    'CentroidOutputPort', false, ...
    'AreaOutputPort', false, ...
    'BoundingBoxOutputPort', true, ...
    'MinimumBlobAreaSource', 'Property', ...
    'MinimumBlobArea', 500);

ShapeInserter = vision.ShapeInserter('BorderColor', 'White');
videoPlayer   = vision.VideoPlayer();

% Track list — each element holds one object's Kalman filter and history
tracks     = struct('kalman', {}, 'centroid', {}, 'missed', {}, 'velHistory', {});
allVelocities = [];

while hasFrame(vidReader)
    frameOrig = readFrame(vidReader);   % keep original for flame rejection
    frame     = frameOrig;

    % --- High-intensity preprocessing per frame ---
    % Applied before GMM so the model learns the tone-compressed background.
    if HIGH_INTENSITY_MODE
        frameGray   = rgb2gray(frameOrig);
        frameClahe  = adapthisteq(frameGray, 'ClipLimit', 0.02, 'NumTiles', [8 8]);
        frameTophat = imtophat(frameClahe, strel('disk', 15));
        framePre    = frameClahe - frameTophat;
        frame       = cat(3, framePre, framePre, framePre);
    end

    % Apply dynamic ROI mask before detection
    [~, frame] = segmentImage(frame, ROI_RECT);

    % --- Foreground mask with morphological cleanup (GMM) ---
    fgmask = detector(frame);
    mask   = imopen(fgmask, strel('rectangle', [10, 10]));
    mask   = imclose(mask,  strel('rectangle', [15, 15]));
    mask   = imfill(mask, 'holes');

    % --- Active flame rejection (three-stage) ---
    % Runs after morphological cleanup, before blob analysis.
    % Each stage removes a different type of flame false-positive.
    if HIGH_INTENSITY_MODE

        % Stage 1 — Saturation mask
        % Pixels at near-maximum intensity are physically saturated by the
        % flame/plume. They cannot be the object body. Remove them and dilate
        % slightly to also catch the bloom halo around the saturated core.
        origGray  = rgb2gray(frameOrig);
        saturated = origGray > 240;
        saturated = imdilate(saturated, strel('disk', 5));
        mask      = mask & ~saturated;

        % Stage 2 — Colour-based flame rejection using L*a*b* channels
        % Flames are orange/yellow: high a* (red-green axis) and high b*
        % (blue-yellow axis). The object body is neutral metal: low a*, low b*.
        % Pixels matching a warm-colour signature are removed from the mask.
        labFrame     = rgb2lab(frameOrig);
        aChannel     = labFrame(:, :, 2);   % a*: negative=green, positive=red
        bChannel     = labFrame(:, :, 3);   % b*: negative=blue, positive=yellow
        flameColour  = (aChannel > 20) & (bChannel > 20);
        mask         = mask & ~flameColour;

        % Stage 3 — Blob-level intensity and shape filter
        % After the pixel-level removals above, surviving blobs are checked:
        %   - Mean intensity > 180 on the CLAHE image  → still too bright, likely residual flame
        %   - Solidity < 0.5  → irregular/turbulent shape, characteristic of flame, not a rigid body
        procGray     = rgb2gray(frame);
        blobStats    = regionprops(mask, procGray, ...
                           'MeanIntensity', 'Solidity', 'PixelIdxList');
        for b = 1:numel(blobStats)
            if blobStats(b).MeanIntensity > 180 || blobStats(b).Solidity < 0.5
                mask(blobStats(b).PixelIdxList) = 0;
            end
        end
    end

    % --- Bounding boxes and current centroids ---
    bbox      = Blob(mask);
    annotated = ShapeInserter(frame, bbox);
    stats    = regionprops(mask, 'Centroid');

    if isempty(stats)
        currCentroids = zeros(0, 2);
    else
        currCentroids = reshape([stats.Centroid], 2, [])';   % Nx2
    end

    nDetections = size(currCentroids, 1);
    nTracks     = numel(tracks);

    % --- Kalman predict step: advance every active track ---
    predictedPos = zeros(nTracks, 2);
    for t = 1:nTracks
        pred = predict(tracks(t).kalman);
        predictedPos(t, :) = pred(1:2);
    end

    % --- Hungarian assignment: minimise total centroid distance ---
    if nTracks > 0 && nDetections > 0
        costMatrix = zeros(nTracks, nDetections);
        for t = 1:nTracks
            for d = 1:nDetections
                costMatrix(t, d) = norm(predictedPos(t,:) - currCentroids(d,:));
            end
        end
        [assignments, unassignedTracks, unassignedDets] = ...
            assignDetectionsToTracks(costMatrix, costThreshold);
    else
        assignments      = zeros(0, 2);
        unassignedTracks = 1:nTracks;
        unassignedDets   = 1:nDetections;
    end

    % --- Kalman correct step for matched track-detection pairs ---
    for k = 1:size(assignments, 1)
        t = assignments(k, 1);
        d = assignments(k, 2);

        prevPos   = predictedPos(t, :);
        corrected = correct(tracks(t).kalman, currCentroids(d, :));
        currPos   = corrected(1:2);

        tracks(t).centroid = currPos;
        tracks(t).missed   = 0;

        % Velocity from displacement of Kalman-smoothed positions
        disp_pix    = norm(currPos - prevPos);
        vel_mmpersec = disp_pix * Scale * frameRate;
        tracks(t).velHistory(end+1) = vel_mmpersec; %#ok<AGROW>
        allVelocities(end+1)        = vel_mmpersec; %#ok<AGROW>
    end

    % --- Increment missed counter for unmatched tracks ---
    for k = unassignedTracks
        tracks(k).missed = tracks(k).missed + 1;
    end

    % --- Spawn new tracks for unmatched detections ---
    for d = unassignedDets
        % ConstantVelocity model: state = [x, y, vx, vy]
        % Args: motionModel, initialLocation, initialEstimateError,
        %       motionNoise, measurementNoise
        kf = configureKalmanFilter('ConstantVelocity', ...
            currCentroids(d, :), [2, 1], [5, 5], 100);
        newTrack.kalman     = kf;
        newTrack.centroid   = currCentroids(d, :);
        newTrack.missed     = 0;
        newTrack.velHistory = [];
        tracks(end+1) = newTrack; %#ok<AGROW>
    end

    % --- Prune tracks that have been lost too long ---
    tracks = tracks([tracks.missed] <= maxMissedFrames);

    videoPlayer(annotated);
end

release(videoPlayer)

if ~isempty(allVelocities)
    Final_Velocity_mmps = mean(allVelocities)
else
    warning('No velocity data computed. Check blob detection parameters.');
end

%% SECTION 5: Hough Transform for Line/Edge Direction Analysis
clc;
close all;
warning off;
ROI_RECT = [];

object = VideoReader('input_video.mp4');
RGB = read(object, 170);
figure, imshow(RGB)
title('Original Image');
impixelinfo

% Dynamic ROI segmentation
[BW, maskedImage] = segmentImage(RGB, ROI_RECT);
frame = maskedImage;

GR = rgb2gray(frame);

% Sobel edge detection (both directions)
BW1 = edge(GR, 'sobel', 0.04, 'both');
figure, imshow(BW1)

% Hough transform
[H, T, R] = hough(BW1);
P = houghpeaks(H, 25, 'threshold', ceil(0.14 * max(H(:))));

figure, imshow(H, [], 'XData', T, 'YData', R, 'InitialMagnification', 'fit');
xlabel('\theta'), ylabel('\rho');
axis on, axis normal, hold on;
x = T(P(:, 2)); y = R(P(:, 1));
figure, plot(x, y, 's', 'color', 'red');

% Detect and draw Hough lines
lines = houghlines(BW1, T, R, P, 'FillGap', 80, 'MinLength', 5);
figure, imshow(frame), hold on
max_len = 0;
for k = 1:length(lines)
    xy = [lines(k).point1; lines(k).point2];
    plot(xy(:, 1), xy(:, 2), 'LineWidth', 2, 'Color', 'green');

    x1 = xy(1, 1); y1 = xy(1, 2);
    x2 = xy(2, 1); y2 = xy(2, 2);
    if (x2 - x1) ~= 0
        slope = (y2 - y1) / (x2 - x1);
        if slope > 20
            slope1(k, :) = slope;
        end
    end

    plot(xy(1, 1), xy(1, 2), 'x', 'LineWidth', 1, 'Color', 'yellow');
    plot(xy(2, 1), xy(2, 2), 'x', 'LineWidth', 1, 'Color', 'red');

    len = norm(lines(k).point1 - lines(k).point2);
    if len > max_len
        max_len = len;
        xy_long = xy;
    end
end
plot(xy_long(:, 1), xy_long(:, 2), 'LineWidth', 1, 'Color', 'cyan');
