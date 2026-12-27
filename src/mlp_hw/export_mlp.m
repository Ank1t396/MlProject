function export_mlp(q, feature_file, out_dir, n_vec, seed)
%EXPORT_MLP  Hex files (readmemh style) and test vectors for the hardware chat.
    if ~isfolder(out_dir), mkdir(out_dir); end
    L = numel(q.W);
    for l = 1:L
        % order: unit 1 (all its inputs), then unit 2, ...
        write_hex(fullfile(out_dir, sprintf('w_layer%d.hex', l)), reshape(q.W{l}', [], 1), 8);
        write_hex(fullfile(out_dir, sprintf('b_layer%d.hex', l)), q.b{l}, 32);
    end
    write_hex(fullfile(out_dir, 'input_shift.hex'), q.ein(:), 8);

    S = load(feature_file, 'F');  F = S.F;
    rows = find(F.ytest ~= 5);
    st = RandStream('mt19937ar', 'Seed', seed);
    rows = sort(rows(randperm(st, numel(rows), min(n_vec, numel(rows)))));
    [pred, accOut, Xq] = mlp_int_infer(q, double(F.Xtest(rows, :)));
    write_hex(fullfile(out_dir, 'tv_inputs_int8.hex'), reshape(Xq', [], 1), 8);
    write_hex(fullfile(out_dir, 'tv_outputs_int32.hex'), reshape(accOut', [], 1), 32);
    write_hex(fullfile(out_dir, 'tv_class.hex'), pred - 1, 8);

    fid = fopen(fullfile(out_dir, 'model_info.txt'), 'w');
    assert(fid > 0, 'Cannot write model_info.txt');
    fprintf(fid, 'inputs %d\n', size(q.W{1}, 2));
    fprintf(fid, 'layer_outputs %s\n', mat2str(cellfun(@(w) size(w, 1), q.W)));
    fprintf(fid, 'input_exponent_per_column (xq = floor(x*2^e+0.5), sat +-127): %s\n', mat2str(q.ein));
    fprintf(fid, 'timing_columns %s limit %g (apply before scaling)\n', mat2str(q.rrCols(:)'), q.rr_limit);
    fprintf(fid, 'weight_exponent_per_layer %s\n', mat2str(q.e_weight));
    fprintf(fid, 'activation_exponent_per_layer %s\n', mat2str(q.e_act));
    fprintf(fid, 'right_shift_per_hidden_layer %s\n', mat2str(q.sh));
    fprintf(fid, 'rounding: add 2^(shift-1), then arithmetic shift right; then ReLU and limit to 127\n');
    fprintf(fid, 'bias: int32, added into the accumulator. output: largest value wins, tie = lowest index\n');
    fprintf(fid, 'hex: two''s complement, one value per line. weights: unit by unit. tv: beat by beat\n');
    fprintf(fid, 'classes: 0=N 1=S 2=V 3=F | test vectors %d, seed %d\n', numel(rows), seed);
    fclose(fid);
end

function write_hex(file, v, bits)
    fid = fopen(file, 'w');
    assert(fid > 0, 'Cannot write %s', file);
    fprintf(fid, ['%0' num2str(bits / 4) 'X\n'], mod(v, 2^bits));
    fclose(fid);
end
