% Run focused parcel and PI probes, keeping native values and failure reports.
args = argv();
addpath(args{1}, '-begin');
addpath(args{2}, '-begin');
cases = jsondecode(fileread(args{3}));
if isstruct(cases), cases=num2cell(cases); end
records = cell(numel(cases), 1);
for i=1:numel(cases)
  c=cases{i};
  if strcmp(c.kind, 'cape')
    inputs={c.tp,c.rp,c.pp,c.t(:),c.r(:),c.p(:),c.ascent};
    try
      [w,to,flag]=cape_native(inputs{:});
    catch err
      if ~strcmp(c.id, 'above-retained-sounding')
        rethrow(err);
      end
      records{i}=struct('error',err.message,'identifier',err.identifier);
      continue;
    end
    [wc,tc,fc,d]=cape_observed(inputs{:});
    assert(isequaln([wc tc fc],[w to flag]));
    records{i}=struct('native_cape',[w to flag], 'parcel',d);
  else
    inputs={c.sst,c.msl,c.p(:),c.t(:),c.r(:)};
    [p,v,t,f]=pcmin(inputs{:});
    [po,vo,to,fo,state,history]=pcmin_observed(inputs{:});
    assert(isequaln([p v t f],[po vo to fo]));
    [pz,vz,tz,fz]=pcmin_stop(inputs{:});
    [pe,ve,te,fe]=pcmin_epsilon(inputs{:});
    [pc,vc,tc,fc]=feval(c.cutoff_model,inputs{:});
    [ps,vs,ts,fs,ss,hs]=feval(c.adapted,inputs{:});
    records{i}=struct('official',[p v t f], 'state',state, 'history',history, ...
                      'stop',[pz vz tz fz],'epsilon',[pe ve te fe],'cutoff',[pc vc tc fc], ...
                      'adapted',[ps vs ts fs], 'adapted_state',ss,'adapted_history',hs);
  end
end
output=fopen(args{4},'w');
assert(output >= 0);
fputs(output,jsonencode(records));
assert(fclose(output)==0);
