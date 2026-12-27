function [q, rep] = quantize_mlp(model_file, feature_file, seed_index, rr_limit)
%QUANTIZE_MLP  Post-training int8 quantisation, power-of-two scales.
%  All scales are calibrated on DS1 only. DS2 is used only to report.
%  rr_limit: saturation limit for timing columns ([] = the training cap).

    M = load(model_file, 'res');  r = M.res;
    L_ = load(feature_file, 'F'); F = L_.F;
    Xtr = double(F.Xtrain(F.ytrain ~= 5, :));
    keep = F.ytest ~= 5;
    Xte = double(F.Xtest(keep, :));  yte = double(F.ytest(keep));
    rr = F.rrCols;
    if isempty(rr_limit), rr_limit = r.rr_cap; end

    % float reference: exactly what was evaluated in training
    Ftr = Xtr;  Ftr(:, rr) = min(Ftr(:, rr), r.rr_cap);
    Fte = Xte;  Fte(:, rr) = min(Fte(:, rr), r.rr_cap);
    net = r.nets{seed_index};
    L = numel(net.W);
    sc = r.scale;

    % input u = x ./ sc (sc is a power of two, so this is a shift per input)
    W = net.W;  b = net.b;
    W{1} = net.W{1} .* sc;
    Cal = Xtr;  Cal(:, rr) = min(Cal(:, rr), rr_limit);
    U = abs(Cal ./ sc);
    groups = {F.rrCols, F.morphCols, F.extraCols};
    top = 0;
    for g = 1:3
        if ~isempty(groups{g})
            top = max(top, prctile(reshape(U(:, groups{g}), [], 1), 99.9));
        end
    end
    if top <= 0, top = 1; end
    ea = floor(log2(127 / top));

    q = struct();
    q.rrCols = rr;  q.rr_limit = rr_limit;
    q.ein = ea - log2(sc);
    q.e_input = ea;  q.W = cell(1, L);  q.b = cell(1, L);
    q.e_weight = zeros(1, L);  q.e_act = zeros(1, L);  q.sh = zeros(1, L - 1);

    A = Ftr;                                   % float activations on DS1
    for l = 1:L
        ew = floor(log2(127 / max(abs(W{l}(:)))));
        q.W{l} = min(127, max(-127, floor(W{l} * 2^ew + 0.5)));
        q.b{l} = floor(b{l}(:) * 2^(ea + ew) + 0.5);
        assert(all(abs(q.b{l}) < 2^31), 'Bias does not fit int32.');
        q.e_weight(l) = ew;  q.e_act(l) = ea;
        if l < L
            A = max(A * net.W{l}' + net.b{l}(:)', 0);
            p = prctile(A(:), 99.9);
            if p <= 0, p = 1; end
            q.sh(l) = max(ea + ew - floor(log2(127 / p)), 0);
            ea = ea + ew - q.sh(l);
        end
    end

    % ---- compare float and integer on DS2 ----
    Af = Fte;
    for l = 1:L
        Af = Af * net.W{l}' + net.b{l}(:)';
        if l < L, Af = max(Af, 0); end
    end
    [~, pf] = max(Af, [], 2);
    [pi_, ~, Xq, maxAcc, bound] = mlp_int_infer(q, Xte);

    [mf, rf] = scores(yte, pf);
    [mi, ri] = scores(yte, pi_);
    rep = struct('agree_pct', 100 * mean(pf == pi_), 'macroF1_float', mf, 'macroF1_int', mi, ...
        'recall_float', rf, 'recall_int', ri, 'max_acc', maxAcc, 'acc_bound', bound, ...
        'input_saturated_pct', 100 * mean(abs(Xq(:)) == 127));
end

function [macro, recall] = scores(y, p)
    cm = accumarray([y(:) p(:)], 1, [4 4]);
    tp = diag(cm);  nt = sum(cm, 2);  np = sum(cm, 1)';
    f1 = 2 * tp ./ (nt + np);  f1(isnan(f1)) = 0;
    recall = tp ./ nt;  recall(isnan(recall)) = 0;
    recall = 100 * recall';
    macro = mean(f1);
end
