% Regenerates the reference permutation sets with FSL PALM itself (Octave or MATLAB).
% Usage:  octave --no-gui make_fixtures.m /path/to/PALM
% For every design it writes
%   NAME.eb.csv     the block file as a user would pass it to -eb / --eb
%   NAME.flags      "", "--whole" or "--within --whole" (one-column files only)
%   NAME.perms.txt  every permutation PALM allows, one per line (1-based indices)
args = argv();
addpath(args{1});

function write_fixture(name, EB, flags)
  N = size(EB,1);
  dlmwrite([name '.eb.csv'], EB, ',');
  fid = fopen([name '.flags'],'w'); fprintf(fid,'%s\n',flags); fclose(fid);
  % Same steps as palm_takeargs.m
  if isvector(EB)
    if strcmp(flags,'--within --whole'), B = [+ones(N,1) +EB(:) (1:N)'];
    elseif strcmp(flags,'--whole'),      B = [+ones(N,1) -EB(:) (1:N)'];
    else                                 B = [-ones(N,1) +EB(:) (1:N)'];
    end
  else
    B = EB;
  end
  B = palm_reindex(B,'fixleaves');
  Ptree = palm_tree(B,(1:N)');
  maxP = palm_maxshuf(Ptree,'perms');
  P = palm_permtree(Ptree,maxP,false,true,maxP);
  dlmwrite([name '.perms.txt'], P', ' ');
  printf('%-22s N=%2d  permutations=%d\n', name, N, maxP);
end

write_fixture('within',      [1 1 1 2 2 2 3 3]', '');
write_fixture('whole',       [1 1 2 2 3 3 4 4]', '--whole');
write_fixture('both',        [1 1 2 2 3 3]',     '--within --whole');
write_fixture('free2col',    [1 1;1 2;1 3;1 4;1 5], '');
write_fixture('fixleaves',   [1 1;1 1;1 2;1 2;1 3;1 3], '');
% leaf labels not in row order, and negative labels: decides who maps to whom
write_fixture('leaforder',   [1 -1 2;1 -1 1;1 -2 1;1 -2 2;1 -3 2;1 -3 1], '');
write_fixture('negorder',    [1 -5 -1;1 -5 -2;1 -7 -2;1 -7 -1;1 -2 -1;1 -2 -2], '');
% family structure in the style of hcp2blocks: [-1 famtype famid sibtype subject]
hcp = [ -1 1 -1 1 1; -1 1 -1 1 2;            % MZ pair
        -1 1 -2 1 3; -1 1 -2 1 4;
        -1 2 -3 1 5; -1 2 -3 1 6; -1 2 -3 1 7;   % three full sibs
        -1 2 -4 1 8; -1 2 -4 1 9; -1 2 -4 1 10;
        -1 3 -5 1 11; -1 3 -5 1 12; -1 3 -5 2 13;  % DZ pair + one sib
        -1 3 -6 1 14; -1 3 -6 1 15; -1 3 -6 2 16 ];
write_fixture('hcp',         hcp, '');
% the same families with rows scrambled (PALM keeps the user's row order)
rp = [7 2 16 5 11 1 14 9 3 12 6 15 4 10 13 8];
write_fixture('hcp_scrambled', hcp(rp,:), '');
