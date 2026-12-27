function out = train_eval_mlp(feature_file, opt)
%TRAIN_EVAL_MLP  Small ReLU MLP on one CONTRACT feature file.
%  Hidden sizes and training are chosen with DS1 only (folds grouped by record).
%  Q rows (label 5) are removed from training and from all scores.
%  opt fields: weighting ('empirical' | 'balanced'), grid (cell of layer sizes),
%              nfolds, seeds, cv_seed, iter_limit, lambda

    L = load(feature_file, 'F');  F = L.F;
    keep = F.ytrain ~= 5;  Xtr = double(F.Xtrain(keep, :)); ytr = double(F.ytrain(keep)); ptr = F.ptrain(keep);
    keep = F.ytest  ~= 5;  Xte = double(F.Xtest(keep, :));  yte = double(F.ytest(keep));  pte = F.ptest(keep);
    assert(isempty(intersect(ptr, pte)), 'LEAKAGE: a record is in both train and test.');
    assert(~any(isnan(Xtr(:))) && ~any(isnan(Xte(:))), 'NaN in features.');

    % ---- cap very long RR values. The cap comes from DS1 only and is a power of two ----
    rr = F.rrCols;
    top = prctile(reshape(Xtr(:, rr), [], 1), 99.9);
    rr_cap = 2 ^ ceil(log2(top));
    n_clip = [sum(sum(Xtr(:, rr) > rr_cap)), sum(sum(Xte(:, rr) > rr_cap))];
    Xtr(:, rr) = min(Xtr(:, rr), rr_cap);
    Xte(:, rr) = min(Xte(:, rr), rr_cap);
    fprintf('  RR cap %g (DS1 99.9th percentile %.3f) | values capped: train %d, test %d\n', rr_cap, top, n_clip);

    switch opt.weighting
        case 'empirical', prior = 'empirical';
        case 'balanced',  prior = 'uniform';
        otherwise, error('Unknown weighting %s', opt.weighting);
    end

    % ---- patient-level cross-validation inside DS1 ----
    recs = unique(ptr);
    rng(opt.cv_seed);
    recs = recs(randperm(numel(recs)));
    nf = min(opt.nfolds, numel(recs));
    fold_of_rec = mod(0:numel(recs)-1, nf) + 1;
    [~, loc] = ismember(ptr, recs);
    fold = fold_of_rec(loc);  fold = fold(:);

    nG = numel(opt.grid);
    cv_f1 = zeros(nG, 1);
    for g = 1:nG
        cm = zeros(4);
        for k = 1:nf
            tr = fold ~= k;  va = fold == k;
            [mu, sc] = scaling(Xtr(tr, :));
            rng(opt.cv_seed);
            mdl = fit_net((Xtr(tr, :) - mu) ./ sc, ytr(tr), opt.grid{g}, prior, opt);
            pred = predict(mdl, (Xtr(va, :) - mu) ./ sc);
            cm = cm + accumarray([ytr(va) pred(:)], 1, [4 4]);
        end
        m = metrics(cm);
        cv_f1(g) = m.macro;
        fprintf('  CV layers %-8s macro-F1 %.3f\n', mat2str(opt.grid{g}), cv_f1(g));
    end
    [~, best] = max(cv_f1);
    layers = opt.grid{best};

    % ---- final training on all DS1, one test on DS2 per seed ----
    [mu, sc] = scaling(Xtr);
    Ztr = (Xtr - mu) ./ sc;  Zte = (Xte - mu) ./ sc;
    pats = unique(pte);  nP = numel(pats);
    [~, pidx] = ismember(pte, pats);
    nS = numel(opt.seeds);
    percm = zeros(4, 4, nP);
    pred_all = zeros(numel(yte), nS);
    acc = zeros(nS, 1); macro = zeros(nS, 1);
    sens = zeros(nS, 4); ppv = zeros(nS, 4); f1 = zeros(nS, 4);
    nets = cell(nS, 1);
    fold_agree = zeros(nS, 1);

    for s = 1:nS
        rng(opt.seeds(s));
        mdl = fit_net(Ztr, ytr, layers, prior, opt);
        assert(isequal(double(mdl.ClassNames(:))', 1:4), 'Expected classes 1..4.');
        pred = predict(mdl, Zte);  pred = pred(:);
        pred_all(:, s) = pred;
        this = accumarray([yte pred pidx(:)], 1, [4 4 nP]);
        percm = percm + this / nS;
        m = metrics(sum(this, 3));
        acc(s) = m.acc; macro(s) = m.macro; sens(s, :) = m.sens'; ppv(s, :) = m.ppv'; f1(s, :) = m.f1';
        fprintf('  seed %d: accuracy %.2f %% | macro-F1 %.3f\n', opt.seeds(s), 100*m.acc, m.macro);

        % fold standardisation into layer 1 and check on raw inputs
        W = mdl.LayerWeights;  b = mdl.LayerBiases;
        net.W = W;  net.b = b;
        net.W{1} = W{1} ./ sc;
        net.b{1} = b{1}(:) - W{1} * (mu ./ sc)';
        nets{s} = net;
        fold_agree(s) = mean(forward(net, Xte) == pred);
    end

    nW = sum(cellfun(@numel, nets{1}.W));
    nB = sum(cellfun(@numel, nets{1}.b));

    out = struct();
    out.setName = F.info.setName;  out.weighting = opt.weighting;
    out.layers = layers;  out.cv_f1 = cv_f1;  out.grid = opt.grid;  out.nfolds = nf;
    out.n_train = numel(ytr);  out.n_test = numel(yte);
    out.acc = acc;  out.macro = macro;  out.sens = sens;  out.ppv = ppv;  out.f1 = f1;
    cm = sum(percm, 3);
    out.cm_rownorm = 100 * cm ./ max(sum(cm, 2), eps);
    out.percm = percm;  out.patients = pats;  out.pred = pred_all;  out.ytest = yte;  out.ptest = pte;
    out.nets = nets;  out.mu = mu;  out.scale = sc;  out.fold_agree = fold_agree;
    out.rr_cap = rr_cap;  out.rr_p999 = top;  out.n_clipped = n_clip;
    out.features_builtOn = F.info.builtOn;
    out.n_params = nW + nB;  out.n_macs = nW;
    out.weight_bytes_int8 = nW;  out.bias_bytes_int32 = 4 * nB;
end

function [mu, sc] = scaling(X)
% Mean and a power-of-two scale (so hardware can divide with a shift).
    mu = mean(X, 1);
    sd = std(X, 0, 1);
    sd(sd == 0) = 1;
    sc = 2 .^ round(log2(sd));
end

function mdl = fit_net(Z, y, layers, prior, opt)
    mdl = fitcnet(Z, y, 'LayerSizes', layers, 'Activations', 'relu', ...
        'Prior', prior, 'Lambda', opt.lambda, 'IterationLimit', opt.iter_limit, ...
        'Standardize', false);
end

function pred = forward(net, X)
    A = X;
    n = numel(net.W);
    for l = 1:n
        A = A * net.W{l}' + net.b{l}(:)';
        if l < n, A = max(A, 0); end
    end
    [~, pred] = max(A, [], 2);
end

function m = metrics(cm)
    tp = diag(cm);  nt = sum(cm, 2);  np = sum(cm, 1)';
    m.sens = tp ./ nt;  m.ppv = tp ./ np;  m.f1 = 2 * tp ./ (nt + np);
    m.sens(isnan(m.sens)) = 0;  m.ppv(isnan(m.ppv)) = 0;  m.f1(isnan(m.f1)) = 0;
    m.acc = sum(tp) / sum(cm(:));
    m.macro = mean(m.f1);
end
