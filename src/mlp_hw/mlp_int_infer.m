function [pred, accOut, Xq, maxAcc, bound] = mlp_int_infer(q, X)
%MLP_INT_INFER  Bit-accurate integer model of the MLP (what the FPGA must do).
%  Values are whole numbers held in doubles (exact far beyond int32 range).
%  1. timing columns are limited to q.rr_limit
%  2. input:  xq = floor(x * 2^ein + 0.5), saturated to [-127, 127]
%  3. layer:  acc = sum(w .* a) + bias                       (int32)
%  4. hidden: a = floor((acc + 2^(sh-1)) / 2^sh), then ReLU, max 127
%             (round-half-up: add half, then arithmetic shift right)
%  5. output: class = index of the largest acc; a tie keeps the LOWEST index

    X(:, q.rrCols) = min(X(:, q.rrCols), q.rr_limit);
    Xq = min(127, max(-127, floor(X .* 2 .^ q.ein + 0.5)));
    A = Xq;
    L = numel(q.W);
    maxAcc = zeros(1, L);  bound = zeros(1, L);
    for l = 1:L
        acc = A * q.W{l}' + q.b{l}';
        maxAcc(l) = max(abs(acc(:)));
        worst = abs(A) * abs(q.W{l})' + abs(q.b{l})';   % limits every partial sum
        bound(l) = max(worst(:));
        assert(bound(l) < 2^31, 'int32 accumulator could overflow in layer %d.', l);
        if l < L
            half = floor(2 ^ (q.sh(l) - 1));
            A = min(127, max(0, floor((acc + half) / 2 ^ q.sh(l))));
        end
    end
    accOut = acc;
    [~, pred] = max(acc, [], 2);
end
