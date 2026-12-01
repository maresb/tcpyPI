% Run a matrix of profiles in one interpreter. Each little-endian float64
% record contains SST, MSL, then the P, T, R vectors, in native pcmin units.
args = argv();
assert(numel(args) == 5);
addpath(args{1}, '-begin');
n = str2double(args{2});
input = fopen(args{3}, 'rb', 'ieee-le');
assert(input >= 0);
profiles = fread(input, [2+3*n, Inf], 'double');
fclose(input);
out = NaN(4, columns(profiles));
for k = 1:columns(profiles)
  x = profiles(:, k);
  [out(1,k), out(2,k), out(3,k), out(4,k)] = feval(args{5}, ...
    x(1), x(2), x(3:2+n), x(3+n:2+2*n), x(3+2*n:end));
end
output = fopen(args{4}, 'wb', 'ieee-le');
assert(output >= 0);
assert(fwrite(output, out, 'double') == numel(out));
assert(fclose(output) == 0);
