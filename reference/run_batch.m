% Run a matrix of profiles in one interpreter. Each little-endian float64
% record contains SST, MSL, then the P, T, R vectors, in native pcmin units.
args = argv();
assert(numel(args) == 6);
addpath(args{1}, '-begin');
n = str2double(args{2});
input = fopen(args{3}, 'rb', 'ieee-le');
assert(input >= 0);
profiles = fread(input, [2+3*n, Inf], 'double');
fclose(input);
extra = str2double(args{6});
out = NaN(4+extra, columns(profiles));
for k = 1:columns(profiles)
  x = profiles(:, k);
  inputs = {x(1), x(2), x(3:2+n), x(3+n:2+2*n), x(3+2*n:end)};
  if extra
    [out(1,k), out(2,k), out(3,k), out(4,k), state] = feval(args{5}, inputs{:});
    out(5:end,k) = state(:);
  else
    [out(1,k), out(2,k), out(3,k), out(4,k)] = feval(args{5}, inputs{:});
  end
end
output = fopen(args{4}, 'wb', 'ieee-le');
assert(output >= 0);
assert(fwrite(output, out, 'double') == numel(out));
assert(fclose(output) == 0);
