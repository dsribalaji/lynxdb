package opt

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/lynxbase/lynxdb/pkg/ir"
)

func affineApplied(applied []Applied) int {
	n := 0
	for _, a := range applied {
		if a.Rule == "fold-affine-aggregates" {
			n += a.Count
		}
	}
	return n
}

// findAggregates returns every Aggregate node in the plan.
func findAggregates(p *ir.Plan) []*ir.Aggregate {
	var aggs []*ir.Aggregate
	ir.WalkPlan(p.Root, func(n ir.Node) bool {
		if a, ok := n.(*ir.Aggregate); ok {
			aggs = append(aggs, a)
		}
		return true
	})
	return aggs
}

// findPostAggregateCompute returns a Compute whose input is an Aggregate,
// i.e. the Compute the rule adds above a rewritten aggregate, or nil.
func findPostAggregateCompute(p *ir.Plan) *ir.Compute {
	var found *ir.Compute
	ir.WalkPlan(p.Root, func(n ir.Node) bool {
		if found == nil {
			if comp, ok := n.(*ir.Compute); ok {
				if _, isAgg := comp.Input.(*ir.Aggregate); isAgg {
					found = comp
				}
			}
		}
		return true
	})
	return found
}

func typedScan() (*ir.Scan, *ir.FieldRef, *ir.FieldRef) {
	scan := &ir.Scan{
		Sources: []ir.Source{{Name: "t"}},
		Out: ir.ClosedSchema(
			ir.Column{Name: "x", Type: ir.Int},
			ir.Column{Name: "f", Type: ir.Float},
			ir.Column{Name: "m", Type: ir.Any},
			ir.Column{Name: "s", Type: ir.String},
			ir.Column{Name: "g", Type: ir.String},
			ir.Column{Name: "k", Type: ir.String},
		),
	}
	return scan, &ir.FieldRef{Name: "x", T: ir.Int}, &ir.FieldRef{Name: "f", T: ir.Float}
}

// affineSum builds sum(expr) named name; avg switches the function.
func affineSum(name string, fn *ir.Func, arg ir.Expr, outType ir.Type) ir.NamedAgg {
	return ir.NamedAgg{Name: name, Agg: &ir.AggCall{Func: fn, Args: []ir.Expr{arg}, T: outType}}
}

// TestFoldAffineAggregatesExactConstants checks the constants whose rewrite
// provably preserves row-level arithmetic: they fold onto shared base
// aggregates and the output schema is restored exactly.
func TestFoldAffineAggregatesExactConstants(t *testing.T) {
	t.Parallel()
	scan, x, f := typedScan()
	sumFunc := ir.MustFunc("sum")
	avgFunc := ir.MustFunc("avg")

	t.Run("identity_constants_fold_to_shared_aggregates", func(t *testing.T) {
		agg := &ir.Aggregate{
			Input:  scan,
			Groups: []ir.NamedExpr{{Name: "g", Expr: &ir.FieldRef{Name: "g", T: ir.String}}},
			Aggs: []ir.NamedAgg{
				affineSum("s1", sumFunc, &ir.Binary{Op: ir.OpAdd, L: x, R: ir.IntLit(0), T: ir.Int}, ir.Int),
				affineSum("s2", sumFunc, &ir.Binary{Op: ir.OpSub, L: x, R: ir.IntLit(0), T: ir.Int}, ir.Int),
				affineSum("s3", sumFunc, &ir.Binary{Op: ir.OpMul, L: x, R: ir.IntLit(1), T: ir.Int}, ir.Int),
				affineSum("f1", sumFunc, &ir.Binary{Op: ir.OpAdd, L: f, R: ir.FloatLit(0), T: ir.Float}, ir.Float),
				affineSum("f2", sumFunc, &ir.Binary{Op: ir.OpAdd, L: f, R: ir.IntLit(0), T: ir.Float}, ir.Float),
				affineSum("f3", sumFunc, &ir.Unary{Op: ir.OpNeg, X: f, T: ir.Float}, ir.Float),
				affineSum("f4", sumFunc, &ir.Binary{Op: ir.OpSub, L: ir.FloatLit(0), R: f, T: ir.Float}, ir.Float),
				affineSum("f5", sumFunc, &ir.Binary{Op: ir.OpMul, L: f, R: ir.FloatLit(-1), T: ir.Float}, ir.Float),
				affineSum("f6", sumFunc, &ir.Binary{Op: ir.OpMul, L: f, R: ir.IntLit(-1), T: ir.Float}, ir.Float),
				affineSum("a1", avgFunc, &ir.Binary{Op: ir.OpAdd, L: x, R: ir.IntLit(0), T: ir.Int}, ir.Float),
				affineSum("a2", avgFunc, &ir.Unary{Op: ir.OpNeg, X: f, T: ir.Float}, ir.Float),
			},
		}
		optPlan, applied := Optimize(&ir.Plan{Root: agg}, Options{})
		if err := ir.Validate(optPlan); err != nil {
			t.Fatalf("Validate: %v\n%s", err, ir.Render(optPlan))
		}
		if got := affineApplied(applied); got != 1 {
			t.Fatalf("expected the rule to fire once, got %d:\n%s", got, ir.Render(optPlan))
		}
		aggs := findAggregates(optPlan)
		if len(aggs) != 1 {
			t.Fatalf("expected 1 Aggregate, got %d", len(aggs))
		}
		// Two sums (int and float bases) and two avgs (int and float bases).
		if len(aggs[0].Aggs) != 4 {
			t.Fatalf("expected 4 shared base aggregates, got %d:\n%s", len(aggs[0].Aggs), ir.Render(optPlan))
		}
		for _, a := range aggs[0].Aggs {
			switch a.Agg.Func.Name {
			case "sum", "avg":
			default:
				t.Fatalf("unexpected helper aggregate %q", a.Agg.Func.Name)
			}
		}
		comp := findPostAggregateCompute(optPlan)
		if comp == nil {
			t.Fatalf("expected a post-aggregate Compute:\n%s", ir.Render(optPlan))
		}
		// Every folded output maps onto a shared aggregate, negated only when
		// the constant operation flips the sign.
		negated := map[string]bool{"f3": true, "f4": true, "f5": true, "f6": true, "a2": true}
		if len(comp.Assigns) != 11 {
			t.Fatalf("expected 11 assigns, got %d:\n%s", len(comp.Assigns), ir.Render(optPlan))
		}
		for _, as := range comp.Assigns {
			wantNeg := negated[as.Name]
			u, ok := as.Expr.(*ir.Unary)
			if wantNeg {
				if !ok || u.Op != ir.OpNeg {
					t.Fatalf("assign %s: expected negation, got %s", as.Name, ir.Render(optPlan))
				}
			} else if ok && u.Op == ir.OpNeg {
				t.Fatalf("assign %s: unexpected negation, got %s", as.Name, ir.Render(optPlan))
			}
		}
	})

	t.Run("many_terms_dedup_to_one_aggregate", func(t *testing.T) {
		terms := []ir.Expr{
			&ir.Binary{Op: ir.OpAdd, L: f, R: ir.FloatLit(0), T: ir.Float},
			&ir.Binary{Op: ir.OpSub, L: f, R: ir.FloatLit(0), T: ir.Float},
			&ir.Binary{Op: ir.OpMul, L: f, R: ir.FloatLit(1), T: ir.Float},
			&ir.Unary{Op: ir.OpNeg, X: f, T: ir.Float},
			&ir.Binary{Op: ir.OpSub, L: ir.FloatLit(0), R: f, T: ir.Float},
		}
		var aggs []ir.NamedAgg
		for i := 0; i < 90; i++ {
			aggs = append(aggs, affineSum(fmt.Sprintf("s%d", i), sumFunc, terms[i%len(terms)], ir.Float))
		}
		agg := &ir.Aggregate{Input: scan, Aggs: aggs}
		optPlan, applied := Optimize(&ir.Plan{Root: agg}, Options{})
		if err := ir.Validate(optPlan); err != nil {
			t.Fatalf("Validate: %v\n%s", err, ir.Render(optPlan))
		}
		if got := affineApplied(applied); got != 1 {
			t.Fatalf("expected the rule to fire once, got %d:\n%s", got, ir.Render(optPlan))
		}
		if aggs := findAggregates(optPlan); len(aggs) != 1 || len(aggs[0].Aggs) != 1 {
			t.Fatalf("expected one shared base aggregate, got:\n%s", ir.Render(optPlan))
		}
	})
}

// TestFoldAffineAggregatesUnprovableConstantsStayUnfolded checks that the
// rewrite never touches a constant operation that could wrap an int64 or
// round a float64 per row.
func TestFoldAffineAggregatesUnprovableConstantsStayUnfolded(t *testing.T) {
	t.Parallel()
	scan, x, f := typedScan()
	sumFunc := ir.MustFunc("sum")
	anyMetric := &ir.FieldRef{Name: "m", T: ir.Any}
	strMetric := &ir.FieldRef{Name: "s", T: ir.String}

	cases := []struct {
		name string
		expr ir.Expr
	}{
		// Int-typed base: every nonzero or sign-flipping constant can wrap.
		{"int_add", &ir.Binary{Op: ir.OpAdd, L: x, R: ir.IntLit(5), T: ir.Int}},
		{"int_sub", &ir.Binary{Op: ir.OpSub, L: x, R: ir.IntLit(3), T: ir.Int}},
		{"int_rsub", &ir.Binary{Op: ir.OpSub, L: ir.IntLit(10), R: x, T: ir.Int}},
		{"int_mul", &ir.Binary{Op: ir.OpMul, L: x, R: ir.IntLit(2), T: ir.Int}},
		{"int_mul_neg_one", &ir.Binary{Op: ir.OpMul, L: x, R: ir.IntLit(-1), T: ir.Int}},
		{"int_neg", &ir.Unary{Op: ir.OpNeg, X: x, T: ir.Int}},
		{"int_mul_zero", &ir.Binary{Op: ir.OpMul, L: x, R: ir.IntLit(0), T: ir.Int}},
		{"int_add_float_const", &ir.Binary{Op: ir.OpAdd, L: x, R: ir.FloatLit(1.5), T: ir.Float}},
		{"int_sub_float_const", &ir.Binary{Op: ir.OpSub, L: x, R: ir.FloatLit(0.5), T: ir.Float}},
		{"int_mul_float_const", &ir.Binary{Op: ir.OpMul, L: x, R: ir.FloatLit(2), T: ir.Float}},
		{"int_mul_float_zero", &ir.Binary{Op: ir.OpMul, L: x, R: ir.FloatLit(0), T: ir.Float}},
		// Float-typed base: only identity constants are exact.
		{"float_add", &ir.Binary{Op: ir.OpAdd, L: f, R: ir.FloatLit(1), T: ir.Float}},
		{"float_sub", &ir.Binary{Op: ir.OpSub, L: f, R: ir.FloatLit(2.5), T: ir.Float}},
		{"float_rsub", &ir.Binary{Op: ir.OpSub, L: ir.FloatLit(3), R: f, T: ir.Float}},
		{"float_mul", &ir.Binary{Op: ir.OpMul, L: f, R: ir.FloatLit(2), T: ir.Float}},
		{"float_mul_one_half", &ir.Binary{Op: ir.OpMul, L: f, R: ir.FloatLit(1.5), T: ir.Float}},
		{"float_mul_zero", &ir.Binary{Op: ir.OpMul, L: f, R: ir.FloatLit(0), T: ir.Float}},
		{"float_add_int_const", &ir.Binary{Op: ir.OpAdd, L: f, R: ir.IntLit(1), T: ir.Float}},
		// Dynamically typed values coerce per row; the aggregate's own
		// coercion and accumulation need not match, so never fold.
		{"any_add_zero", &ir.Binary{Op: ir.OpAdd, L: anyMetric, R: ir.IntLit(0), T: ir.Any}},
		{"any_add_float_zero", &ir.Binary{Op: ir.OpAdd, L: anyMetric, R: ir.FloatLit(0), T: ir.Any}},
		{"any_mul_one", &ir.Binary{Op: ir.OpMul, L: anyMetric, R: ir.IntLit(1), T: ir.Any}},
		{"any_neg", &ir.Unary{Op: ir.OpNeg, X: anyMetric, T: ir.Any}},
		{"any_add", &ir.Binary{Op: ir.OpAdd, L: anyMetric, R: ir.IntLit(1), T: ir.Any}},
		{"string_add_zero", &ir.Binary{Op: ir.OpAdd, L: strMetric, R: ir.IntLit(0), T: ir.String}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			agg := &ir.Aggregate{
				Input: scan,
				Aggs:  []ir.NamedAgg{affineSum("v", sumFunc, tc.expr, tc.expr.Type())},
			}
			optPlan, applied := Optimize(&ir.Plan{Root: agg}, Options{})
			if err := ir.Validate(optPlan); err != nil {
				t.Fatalf("Validate: %v\n%s", err, ir.Render(optPlan))
			}
			if got := affineApplied(applied); got != 0 {
				t.Fatalf("must not fold:\n%s", ir.Render(optPlan))
			}
			aggs := findAggregates(optPlan)
			if len(aggs) != 1 || len(aggs[0].Aggs) != 1 || aggs[0].Aggs[0].Agg.Args[0].String() != tc.expr.String() {
				t.Fatalf("aggregate must stay unchanged:\n%s", ir.Render(optPlan))
			}
		})
	}
}

// TestFoldAffineAggregatesSharedBaseReuse checks that folded aggregates reuse
// safe Compute definitions and aggregate over each distinct filter exactly
// once.
func TestFoldAffineAggregatesSharedBaseReuse(t *testing.T) {
	t.Parallel()
	scan, _, f := typedScan()
	sumFunc := ir.MustFunc("sum")
	fRef := f

	t.Run("eval_then_stats_folds_through_compute", func(t *testing.T) {
		w1 := &ir.Binary{Op: ir.OpAdd, L: fRef, R: ir.FloatLit(0), T: ir.Float}
		w2 := &ir.Binary{Op: ir.OpMul, L: fRef, R: ir.FloatLit(1), T: ir.Float}
		comp := &ir.Compute{
			Input: scan,
			Assigns: []ir.Assign{
				{Name: "w1", Expr: w1},
				{Name: "w2", Expr: w2},
			},
		}
		agg := &ir.Aggregate{
			Input: comp,
			Aggs: []ir.NamedAgg{
				affineSum("s0", sumFunc, fRef, ir.Float),
				affineSum("s1", sumFunc, &ir.FieldRef{Name: "w1", T: ir.Float}, ir.Float),
				affineSum("s2", sumFunc, &ir.FieldRef{Name: "w2", T: ir.Float}, ir.Float),
			},
		}
		optPlan, applied := Optimize(&ir.Plan{Root: agg}, Options{})
		if err := ir.Validate(optPlan); err != nil {
			t.Fatalf("Validate: %v\n%s", err, ir.Render(optPlan))
		}
		if got := affineApplied(applied); got != 1 {
			t.Fatalf("expected the rule to fire once, got %d:\n%s", got, ir.Render(optPlan))
		}
		aggs := findAggregates(optPlan)
		if len(aggs) != 1 || len(aggs[0].Aggs) != 1 {
			t.Fatalf("expected one shared sum(f), got:\n%s", ir.Render(optPlan))
		}
	})

	t.Run("distinct_filters_stay_distinct", func(t *testing.T) {
		f1 := &ir.Binary{Op: ir.OpGt, L: fRef, R: ir.FloatLit(0), T: ir.Bool}
		f2 := &ir.Binary{Op: ir.OpGt, L: fRef, R: ir.FloatLit(10), T: ir.Bool}
		foldable := func() ir.Expr {
			return &ir.Binary{Op: ir.OpAdd, L: fRef, R: ir.FloatLit(0), T: ir.Float}
		}
		agg := &ir.Aggregate{
			Input: scan,
			Aggs: []ir.NamedAgg{
				{Name: "s1", Agg: &ir.AggCall{Func: sumFunc, Args: []ir.Expr{foldable()}, Filter: f1, T: ir.Float}},
				{Name: "s2", Agg: &ir.AggCall{Func: sumFunc, Args: []ir.Expr{foldable()}, Filter: f1, T: ir.Float}},
				{Name: "s3", Agg: &ir.AggCall{Func: sumFunc, Args: []ir.Expr{foldable()}, Filter: f2, T: ir.Float}},
			},
		}
		optPlan, applied := Optimize(&ir.Plan{Root: agg}, Options{})
		if err := ir.Validate(optPlan); err != nil {
			t.Fatalf("Validate: %v\n%s", err, ir.Render(optPlan))
		}
		if got := affineApplied(applied); got != 1 {
			t.Fatalf("expected the rule to fire once, got %d:\n%s", got, ir.Render(optPlan))
		}
		aggs := findAggregates(optPlan)
		if len(aggs) != 1 || len(aggs[0].Aggs) != 2 {
			t.Fatalf("expected one base aggregate per distinct filter (2), got:\n%s", ir.Render(optPlan))
		}
	})
}

// TestFoldAffineAggregatesStructureGuards keeps the rule away from inputs it
// cannot rewrite safely.
func TestFoldAffineAggregatesStructureGuards(t *testing.T) {
	t.Parallel()
	scan, _, f := typedScan()
	sumFunc := ir.MustFunc("sum")
	metric := f

	t.Run("skip_chart_series_child_aggregate", func(t *testing.T) {
		agg := &ir.Aggregate{
			Input:  scan,
			Groups: []ir.NamedExpr{{Name: "k", Expr: &ir.FieldRef{Name: "k", T: ir.String}}},
			Aggs: []ir.NamedAgg{
				affineSum("v", sumFunc, &ir.Binary{Op: ir.OpAdd, L: metric, R: ir.FloatLit(0), T: ir.Float}, ir.Float),
			},
		}
		cs := &ir.ChartSeries{Input: agg, Series: "k", Value: "v"}
		optPlan, applied := Optimize(&ir.Plan{Root: cs}, Options{})
		if err := ir.Validate(optPlan); err != nil {
			t.Fatalf("Validate: %v", err)
		}
		if affineApplied(applied) != 0 {
			t.Fatalf("must not wrap ChartSeries input Aggregate:\n%s", ir.Render(optPlan))
		}
	})

	t.Run("skip_compute_overwritten_base", func(t *testing.T) {
		comp := &ir.Compute{
			Input: scan,
			Assigns: []ir.Assign{
				{Name: "w", Expr: &ir.Binary{Op: ir.OpAdd, L: metric, R: ir.FloatLit(0), T: ir.Float}},
				{Name: "f", Expr: ir.IntLit(0)},
			},
		}
		agg := &ir.Aggregate{
			Input: comp,
			Aggs:  []ir.NamedAgg{affineSum("s", sumFunc, &ir.FieldRef{Name: "w", T: ir.Float}, ir.Float)},
		}
		optPlan, applied := Optimize(&ir.Plan{Root: agg}, Options{})
		if err := ir.Validate(optPlan); err != nil {
			t.Fatalf("Validate: %v", err)
		}
		if affineApplied(applied) != 0 {
			t.Fatalf("must not fold through an overwritten Compute definition:\n%s", ir.Render(optPlan))
		}
	})

	t.Run("skip_non_finite_null_volatile", func(t *testing.T) {
		randFunc := ir.MustFunc("rand")
		cases := []ir.Expr{
			&ir.Binary{Op: ir.OpAdd, L: metric, R: ir.FloatLit(math.NaN()), T: ir.Float},
			&ir.Binary{Op: ir.OpAdd, L: metric, R: ir.FloatLit(math.Inf(1)), T: ir.Float},
			&ir.Binary{Op: ir.OpAdd, L: metric, R: ir.NullLit(), T: ir.Any},
			&ir.Binary{Op: ir.OpMul, L: metric, R: ir.IntLit(0), T: ir.Float},
			&ir.Binary{Op: ir.OpAdd, L: &ir.Call{Func: randFunc, T: ir.Float}, R: ir.IntLit(0), T: ir.Float},
		}
		for i, expr := range cases {
			agg := &ir.Aggregate{
				Input: scan,
				Aggs:  []ir.NamedAgg{affineSum("s", sumFunc, expr, expr.Type())},
			}
			optPlan, applied := Optimize(&ir.Plan{Root: agg}, Options{})
			if err := ir.Validate(optPlan); err != nil {
				t.Fatalf("case %d Validate: %v", i, err)
			}
			if affineApplied(applied) != 0 {
				t.Fatalf("case %d (%s) should not fold:\n%s", i, expr, ir.Render(optPlan))
			}
		}
	})
}

var _ = slices.Contains[[]int, int]
