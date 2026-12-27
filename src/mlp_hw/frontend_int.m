function [Q, valid] = frontend_int(adc, R)
%FRONTEND_INT  63 int8 model inputs from raw ADC samples, as in
%   MODEL_SPEC_FOR_HARDWARE.md. Integers only (held exactly in doubles).
%   adc   : raw MLII samples (whole numbers, not mV)
%   R     : sample index (MATLAB, 1-based) of EVERY beat, in time order
%   Q     : numel(R) x 63, values -127..127
%   valid : false for beat 1 (no previous R), and for a beat whose window
%           R-90..R+30 leaves the record (the spec gives no rule for this).
    adc = double(adc(:));
    R = double(R(:));
    N = numel(R);
    M = [186414 93207 62138 46604 37283 31069 26631 23302];

    off = -30:30;
    e = zeros(1, 61);
    e(off <= -19) = 6;
    e(off >= -18 & off <= -10) = 5;
    e(off >= -9 & off <= -4) = 4;
    e(off >= -3 & off <= 4) = 3;
    e(off >= 5 & off <= 23) = 4;
    e(off >= 24) = 5;

    Q = zeros(N, 63);
    valid = false(N, 1);
    rr = diff(R);
    for i = 2:N
        r = R(i);
        if r - 90 < 1 || r + 30 > numel(adc), continue; end

        k = min(8, i - 1);
        n = min(rr(i-1), 720);
        S = min(sum(rr(i-k:i-1)), 720 * k);
        y = n * 32 + 180;
        q0 = floor(floor(y / 8) * M(1) / 2^23);
        y = S * 64 + 180 * k;
        q1 = floor(floor(y / 8) * M(k) / 2^23);

        B16 = sum(adc(r-90 : r-75));
        d = 16 * adc(r + off).' - B16;
        y = d .* 2.^e + 1600;
        m = floor(y / 128);                                  % y >> 7
        qw = floor((m + 25600) * 41944 / 2^20) - 1024;

        Q(i, :) = max(-127, min(127, [q0 q1 qw]));
        valid(i) = true;
    end
end
