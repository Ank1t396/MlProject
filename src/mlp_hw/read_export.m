function [q, tv] = read_export(d)
%READ_EXPORT  Load the model and test vectors from the exported text files only.
    info = fileread(fullfile(d, 'model_info.txt'));
    n_in  = str2double(field(info, 'inputs\s+(\d+)'));
    sizes = str2num(field(info, 'layer_outputs\s+([^\r\n]+)'));                 %#ok<ST2NM>
    sh    = str2num(field(info, 'right_shift_per_hidden_layer\s+([^\r\n]+)'));  %#ok<ST2NM>
    rr    = str2num(field(info, 'timing_columns\s+(\[[^\]]*\])'));              %#ok<ST2NM>
    lim   = str2double(field(info, 'timing_columns\s+\[[^\]]*\]\s+limit\s+([\d\.]+)'));
    ein   = read_hex(fullfile(d, 'input_shift.hex'), 8)';
    assert(numel(ein) == n_in, 'input_shift.hex has the wrong length.');
    q = struct('rrCols', rr, 'rr_limit', lim, 'ein', ein, 'sh', sh);
    prev = n_in;
    for l = 1:numel(sizes)
        w = read_hex(fullfile(d, sprintf('w_layer%d.hex', l)), 8);
        b = read_hex(fullfile(d, sprintf('b_layer%d.hex', l)), 32);
        assert(numel(w) == prev * sizes(l) && numel(b) == sizes(l), 'Wrong size, layer %d.', l);
        q.W{l} = reshape(w, prev, sizes(l))';
        q.b{l} = b;
        prev = sizes(l);
    end
    if nargout > 1
        tv.class = read_hex(fullfile(d, 'tv_class.hex'), 8);
        n = numel(tv.class);
        tv.x   = reshape(read_hex(fullfile(d, 'tv_inputs_int8.hex'), 8), n_in, n)';
        tv.out = reshape(read_hex(fullfile(d, 'tv_outputs_int32.hex'), 32), prev, n)';
    end
end

function s = field(txt, pattern)
    t = regexp(txt, pattern, 'tokens', 'once');
    assert(~isempty(t), 'model_info.txt: line not found for %s', pattern);
    s = strtrim(t{1});
end

function v = read_hex(file, bits)
    v = hex2dec(char(strsplit(strtrim(fileread(file)))));
    v = v(:);
    neg = v >= 2^(bits - 1);
    v(neg) = v(neg) - 2^bits;
end
