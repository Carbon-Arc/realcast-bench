The sample panel is generated, not stored: `realcast_bench.sample.make_sample()` returns
a deterministic synthetic weekly panel (12 entities, 156 weeks, a few gaps, the
known-future `cov_cal_week_index`). It is not Carbon Arc data. Never put real panel data
here.
