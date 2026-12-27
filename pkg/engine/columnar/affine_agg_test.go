package columnar

import (
	"context"
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/lynxbase/lynxdb/pkg/ir/opt"
	"github.com/lynxbase/lynxdb/pkg/query"
)

// TestFoldAffineAggregatesDifferential runs optimized and unoptimized plans
// over the same data and requires identical output for every aggregate shape,
// including the integer overflow and float rounding cases from issue #536
// where the old rewrite changed results.
func TestFoldAffineAggregatesDifferential(t *testing.T) {
	t.Parallel()
	db, err := Open(Config{})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = db.Close() })

	create := func(name string, docs []string) {
		t.Helper()
		if _, _, err := db.Create(name, Settings{TimeFields: []string{"_time"}}); err != nil {
			t.Fatal(err)
		}
		if len(docs) == 0 {
			return
		}
		if rejected, err := appendTo(db, name, []byte(strings.Join(docs, "\n")+"\n")); err != nil || rejected != 0 {
			t.Fatalf("append %s: %d rejected, %v", name, rejected, err)
		}
	}

	create("empty", nil)
	create("allnull", []string{
		`{"_time":"2026-01-01T00:00:00Z","g":"a","x":null}`,
		`{"_time":"2026-01-01T00:00:01Z","g":"a"}`,
		`{"_time":"2026-01-01T00:00:02Z","g":"b","x":null}`,
	})
	create("ints", []string{
		`{"_time":"2026-01-01T00:00:00Z","g":"a","metric":1920,"flag":1}`,
		`{"_time":"2026-01-01T00:00:01Z","g":"a","metric":1366,"flag":0}`,
		`{"_time":"2026-01-01T00:00:02Z","g":"a","metric":null,"flag":1}`,
		`{"_time":"2026-01-01T00:00:03Z","g":"b","metric":-10,"flag":1}`,
		`{"_time":"2026-01-01T00:00:04Z","g":"b","metric":0,"flag":0}`,
		`{"_time":"2026-01-01T00:00:05Z","g":"c","metric":null,"flag":1}`,
		`{"_time":"2026-01-01T00:00:06Z","g":"c","flag":0}`,
	})
	create("mixed", []string{
		`{"_time":"2026-01-01T00:00:00Z","g":"a","v":10}`,
		`{"_time":"2026-01-01T00:00:01Z","g":"a","v":"20"}`,
		`{"_time":"2026-01-01T00:00:02Z","g":"a","v":"abc"}`,
		`{"_time":"2026-01-01T00:00:03Z","g":"a","v":true}`,
		`{"_time":"2026-01-01T00:00:04Z","g":"a","v":null}`,
		`{"_time":"2026-01-01T00:00:05Z","g":"b","v":"notanumber"}`,
		`{"_time":"2026-01-01T00:00:06Z","g":"b","v":false}`,
		`{"_time":"2026-01-01T00:00:07Z","g":"c","v":1.5}`,
		`{"_time":"2026-01-01T00:00:08Z","g":"c","v":"2.5"}`,
	})
	// Issue #536: per-row scalar arithmetic wraps int64 and rounds float64,
	// while sum and avg accumulate exact values, so these are the values the
	// old rewrite got wrong.
	create("bignums", []string{
		`{"_time":"2026-01-01T00:00:00Z","g":"overflow","x":9223372036854775807}`,
		`{"_time":"2026-01-01T00:00:01Z","g":"overflow","x":-9223372036854775807}`,
		`{"_time":"2026-01-01T00:00:02Z","g":"float","x":1.0e16}`,
		`{"_time":"2026-01-01T00:00:03Z","g":"float","x":-1.0e16}`,
	})
	if err := db.Sync(); err != nil {
		t.Fatal(err)
	}

	// The exact constants still fold onto shared base aggregates.
	cases := []struct {
		name         string
		src          string
		dialect      query.Dialect
		wantFold     bool
		wantColumnar bool
	}{
		{"sql_zero_identity_cast", `SELECT SUM(CAST(x AS DOUBLE) + 0) AS a, SUM(CAST(x AS DOUBLE) - 0.0) AS b, SUM(CAST(x AS DOUBLE) * 1) AS c FROM bignums`, query.DialectSQL, true, true},
		{"ppl_zero_identity_cast", `source=bignums | stats sum(cast(x as double) + 0) as a, sum(cast(x as double) * 1) as b`, query.DialectPPL, true, true},

		{"sql_bignums_grouped", `SELECT g, SUM(x + 1) AS s, AVG(x + 1) AS a FROM bignums GROUP BY g ORDER BY g`, query.DialectSQL, false, true},
		{"ppl_bignums_grouped", `source=bignums | stats sum(x + 1) as s, avg(x + 1) as a by g | sort g`, query.DialectPPL, false, true},
		{"ppl_bignums_eval", `source=bignums | eval w = x + 1 | stats sum(w) as s by g | sort g`, query.DialectPPL, false, true},
		{"sql_bignums_sign_flips", `SELECT SUM(x * 2) AS s2, SUM(-x) AS sneg, SUM(1 - x) AS srsub, SUM(x * -1) AS smulneg, SUM(x - 0.5) AS sf FROM bignums`, query.DialectSQL, false, true},
		{"ppl_bignums_sign_flips", `source=bignums | stats sum(x * 2) as s2, sum(-x) as sneg, sum(1 - x) as srsub, sum(x * -1) as smulneg by g | sort g`, query.DialectPPL, false, true},

		{"sql_allnull_ungrouped", `SELECT SUM(x), SUM(x + 1), SUM(1 - x), SUM(x * 3), SUM(-x), AVG(x + 2) FROM allnull`, query.DialectSQL, false, true},
		{"ppl_allnull_ungrouped", `source=allnull | stats sum(x) as s0, sum(x + 1) as s1, sum(1 - x) as s2, sum(x * 3) as s3, avg(x + 2) as a1`, query.DialectPPL, false, true},
		{"sql_allnull_grouped", `SELECT g, SUM(x + 1) AS s1, AVG(x - 1) AS a1 FROM allnull GROUP BY g ORDER BY g`, query.DialectSQL, false, true},

		{"sql_grouped_mixed_nulls_and_negatives", `SELECT g, SUM(metric) AS s0, SUM(metric + 1) AS s1, SUM(10 + metric) AS s2, SUM(metric - 7) AS s3, SUM(100 - metric) AS s4, SUM(metric * -3) AS s5, SUM(-metric) AS s6, SUM(metric + 1.5) AS sf1, SUM(metric + 0.0) AS sf0, SUM(metric + 0) AS si0, AVG(metric + 2) AS a1, AVG(10 - metric) AS a2, AVG(metric * 2.5) AS a3 FROM ints GROUP BY g ORDER BY g`, query.DialectSQL, false, true},
		{"ppl_grouped_mixed_nulls_and_negatives", `source=ints | stats sum(metric) as s0, sum(metric + 1) as s1, sum(10 + metric) as s2, sum(metric - 7) as s3, sum(100 - metric) as s4, sum(metric * -3) as s5, sum(metric + 1.5) as sf1, avg(metric + 2) as a1, avg(metric * 2.5) as a3 by g | sort g`, query.DialectPPL, false, true},
		{"sql_filtered_aggregates", `SELECT g, SUM(metric + 1) FILTER (WHERE flag = 1) AS sf1, SUM(metric + 2) FILTER (WHERE flag = 1) AS sf2, SUM(metric + 3) FILTER (WHERE flag = 0) AS sf3 FROM ints GROUP BY g ORDER BY g`, query.DialectSQL, false, true},
		{"sql_having_order_limit", `SELECT g, SUM(metric + 5) AS s FROM ints GROUP BY g HAVING SUM(metric + 5) > 0 ORDER BY s DESC LIMIT 2`, query.DialectSQL, false, true},
		{"sql_mixed_dynamic_types_ungrouped", `SELECT SUM(v) AS s0, SUM(v + 1) AS s1, SUM(v - 2) AS s2, SUM(5 - v) AS s3, SUM(v * 3) AS s4, AVG(v + 4) AS a1 FROM mixed`, query.DialectSQL, false, true},
		{"sql_mixed_dynamic_types_grouped", `SELECT g, SUM(v) AS s0, SUM(v + 1) AS s1, SUM(v - 2) AS s2, SUM(v * 3) AS s4, AVG(v + 4) AS a1 FROM mixed GROUP BY g ORDER BY g`, query.DialectSQL, false, true},
		{"ppl_mixed_dynamic_types_grouped", `source=mixed | stats sum(v) as s0, sum(v + 1) as s1, sum(v - 2) as s2, sum(v * 3) as s4, avg(v + 4) as a1 by g | sort g`, query.DialectPPL, false, true},
		{"sql_star_in_name_interleaved_order", `SELECT SUM(metric * 2), COUNT(*), SUM(metric + 1) FROM ints`, query.DialectSQL, false, true},
		{"sql_empty_ungrouped", `SELECT SUM(metric), SUM(metric + 1), SUM(metric - 5), SUM(metric * 2), AVG(metric + 3) FROM empty`, query.DialectSQL, false, true},
		{"ppl_empty_ungrouped", `source=empty | stats sum(metric) as s0, sum(metric + 1) as s1, sum(metric - 5) as s2, avg(metric + 3) as a1`, query.DialectPPL, false, true},
		{"sql_empty_grouped", `SELECT g, SUM(metric + 1), AVG(metric - 2) FROM empty GROUP BY g ORDER BY g`, query.DialectSQL, false, true},
		{"ppl_empty_grouped", `source=empty | stats sum(metric + 1) as s1, avg(metric - 2) as a1 by g | sort g`, query.DialectPPL, false, true},
	}

	ctx := context.Background()
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			compiled, err := query.CompileWith(tc.src, query.Options{Dialect: tc.dialect})
			if err != nil {
				t.Fatalf("compile: %v", err)
			}
			folded := slices.ContainsFunc(compiled.Applied, func(a opt.Applied) bool { return a.Rule == "fold-affine-aggregates" })
			if folded != tc.wantFold {
				t.Fatalf("fold-affine-aggregates fired=%v, want %v; applied=%v\nplan:\n%s", folded, tc.wantFold, compiled.Applied, compiled.Plan)
			}

			optCol, err := Run(ctx, compiled.Plan, db, Options{Now: testNow, Workers: 2})
			if err != nil {
				t.Fatalf("optimized columnar run: %v", err)
			}
			if tc.wantColumnar && !optCol.Columnar {
				t.Fatalf("expected Columnar=true for optimized plan")
			}

			optRow, err := Run(ctx, compiled.Plan, db, Options{Now: testNow, Workers: 1, rows: true})
			if err != nil {
				t.Fatalf("optimized row run: %v", err)
			}

			baseCol, err := Run(ctx, compiled.Logical, db, Options{Now: testNow, Workers: 2})
			if err != nil {
				t.Fatalf("logical columnar run: %v", err)
			}

			gotCol := strings.Join(shownRows(optCol.Maps()), "\n")
			gotRow := strings.Join(shownRows(optRow.Maps()), "\n")
			wantBase := strings.Join(shownRows(baseCol.Maps()), "\n")

			if gotCol != wantBase {
				t.Fatalf("optimized columnar != unoptimized logical:\ngot:\n%s\nwant:\n%s", gotCol, wantBase)
			}
			if gotRow != wantBase {
				t.Fatalf("optimized row != unoptimized logical:\ngot:\n%s\nwant:\n%s", gotRow, wantBase)
			}
			if !slices.Equal(optCol.Columns, baseCol.Columns) {
				t.Fatalf("columns mismatch: got %v, want %v", optCol.Columns, baseCol.Columns)
			}
		})
	}
}

// TestFoldAffineAggregatesStableSemantics pins the row-level values the
// optimizer must preserve for issue #536: integer sums widen to float64
// exactly when the Int128 total leaves the int64 range, and per-row rounding
// never changes a result.
func TestFoldAffineAggregatesStableSemantics(t *testing.T) {
	t.Parallel()
	db, err := Open(Config{})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = db.Close() })

	if _, _, err := db.Create("bignums", Settings{TimeFields: []string{"_time"}}); err != nil {
		t.Fatal(err)
	}
	docs := []string{
		`{"_time":"2026-01-01T00:00:00Z","g":"overflow","x":9223372036854775807}`,
		`{"_time":"2026-01-01T00:00:01Z","g":"overflow","x":-9223372036854775807}`,
		`{"_time":"2026-01-01T00:00:02Z","g":"float","x":1.0e16}`,
		`{"_time":"2026-01-01T00:00:03Z","g":"float","x":-1.0e16}`,
	}
	if rejected, err := appendTo(db, "bignums", []byte(strings.Join(docs, "\n")+"\n")); err != nil || rejected != 0 {
		t.Fatalf("append: %d rejected, %v", rejected, err)
	}
	if err := db.Sync(); err != nil {
		t.Fatal(err)
	}

	ctx := context.Background()
	compiled, err := query.CompileWith(`SELECT g, SUM(x + 1) AS s FROM bignums GROUP BY g ORDER BY g`, query.Options{Dialect: query.DialectSQL})
	if err != nil {
		t.Fatalf("compile: %v", err)
	}
	res, err := Run(ctx, compiled.Plan, db, Options{Now: testNow, Workers: 2})
	if err != nil {
		t.Fatalf("run: %v", err)
	}
	rows := res.Maps()
	if len(rows) != 2 {
		t.Fatalf("expected 2 groups, got %d: %v", len(rows), rows)
	}
	byGroup := make(map[string]float64, len(rows))
	for _, m := range rows {
		byGroup[fmt.Sprint(m["g"].Interface())] = m["s"].Interface().(float64)
	}
	// The old rewrite returned 2.0 for both groups: sum(x) widened once and
	// the +1*count term was added after the fact.
	// overflow: (MaxInt64 + 1) + (-MaxInt64 + 1) = -2^64 + 2, which leaves the
	// int64 range and widens to float64.
	if got := byGroup["overflow"]; math.Abs(got-(-1.8446744073709552e19)) > 1e10 {
		t.Fatalf("overflow group SUM(x + 1) = %v, want -1.8446744073709552e19", got)
	}
	// float: (1e16 + 1) rounds to 1e16 per row and (-1e16 + 1) rounds to
	// -1e16, so the exact row total is 0.
	if got := byGroup["float"]; got != 0 {
		t.Fatalf("float group SUM(x + 1) = %v, want 0", got)
	}
}
