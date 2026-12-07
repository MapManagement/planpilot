use pyo3::{PyResult, exceptions::PyRuntimeError, pyclass, pyfunction};
use savan::nav::facets::Facets;

use crate::{cache, wrappers::wrappers_bindings::PyNavigator};

#[pyclass]
pub struct PlanBasedMetric {
    hypothesis: String,
    total_number_plan: i32,
    restricted_number_plans: i32,
}

#[pyclass]
pub struct CautiousBasedMetric {
    hypothesis: String,
    complete_cautious_cons: Vec<String>,
    restricted_cautious_cons: Vec<String>,
}

#[pyclass]
pub struct SignificanceBasedMetric {
    hypothesis: String,
    complete_facets: Vec<String>,
    available_facets: Vec<String>,
}

#[pyfunction]
pub fn calculate_plan_based_metric(
    nav: &mut PyNavigator,
    route: Vec<String>,
    args: Vec<String>,
) -> PyResult<Vec<PlanBasedMetric>> {
    // Key: hypothesis name; Value: number of plans for that hypothesis and restricted number of
    // plans for that hypothesis
    let mut hypotheses: Vec<PlanBasedMetric> = nav
        .nav
        .atoms()
        .filter(|a| a.starts_with("goal_achieved("))
        .map(|hyp| PlanBasedMetric {
            hypothesis: hyp,
            total_number_plan: 0,
            restricted_number_plans: 0,
        })
        .collect();

    // Get all possible plans per hypothesis
    for hyp in hypotheses.iter_mut() {
        let count = nav
            .nav
            .enumerate_solutions_quietly(None, [hyp.hypothesis.as_str()].into_iter())
            .map_err(|_| PyRuntimeError::new_err("enumerate_solutions_quietly failed"))?;
        hyp.total_number_plan = count as i32;
    }

    // Compare total plan count and possible plans under current facets/observation per hypothesis
    for hyp in hypotheses.iter_mut() {
        let count = nav
            .nav
            .enumerate_solutions_quietly(
                None,
                route.iter().chain(args.iter()).chain([&hyp.hypothesis]),
            )
            .map_err(|_| PyRuntimeError::new_err("enumerate_solutions_quietly failed"))?;
        hyp.restricted_number_plans = count as i32;

        println!("Hypothesis: {:}", hyp.hypothesis);
        println!(
            "Non-restrictive solutions: {:}",
            hyp.restricted_number_plans
        );
        println!("Current solutions: {:}", hyp.total_number_plan);

        if hyp.total_number_plan != 0 {
            println!(
                "Ratio: {:.3}\n",
                hyp.restricted_number_plans as f64 / hyp.total_number_plan as f64
            );
        } else {
            println!("Ratio: {:.3}\n", 0);
        }
    }

    Ok(hypotheses)
}

#[pyfunction]
pub fn calculate_cautious_based_metric(
    nav: &mut PyNavigator,
    route: Vec<String>,
) -> PyResult<Vec<CautiousBasedMetric>> {
    // Key: hypothesis name; Value: all cautious consequences for that hypothesis
    let mut hypotheses: Vec<CautiousBasedMetric> = nav
        .nav
        .atoms()
        .filter(|a| a.starts_with("goal_achieved("))
        .map(|hyp| CautiousBasedMetric {
            hypothesis: hyp,
            complete_cautious_cons: vec![],
            restricted_cautious_cons: vec![],
        })
        .collect();

    // Get all cautious consequences per hypothesis
    for hyp in hypotheses.iter_mut() {
        let consequences = nav
            .nav
            .cautious_consequences([hyp.hypothesis.as_str()].into_iter())
            .ok_or(PyRuntimeError::new_err("cautious_consequences failed"))?;
        let names: Vec<String> = consequences.iter().map(|s| s.to_string()).collect();
        hyp.complete_cautious_cons = names;
    }

    // Compare cautious consequences and cautious consequences hit by facets/observations per
    // hypothesis
    for hyp in hypotheses.iter_mut() {
        println!("Hypothesis: {:}", hyp.hypothesis);
        println!("Route: {:?}", route);

        hyp.restricted_cautious_cons = hyp
            .complete_cautious_cons
            .iter()
            .filter(|c| route.contains(c))
            .cloned()
            .collect();

        let overlap_count = hyp.restricted_cautious_cons.len();

        println!(
            "Total number of cautious consequences: {:}",
            hyp.complete_cautious_cons.len()
        );
        println!(
            "Cautious consequences hit by observations: {:}",
            overlap_count
        );

        if !hyp.complete_cautious_cons.is_empty() {
            println!(
                "Ratio: {:.3}\n",
                overlap_count as f64 / hyp.complete_cautious_cons.len() as f64
            );
        } else {
            println!("Ratio: {:.3}\n", 0);
        }
    }

    Ok(hypotheses)
}

#[pyfunction]
pub fn calculate_significance_based_metric(
    nav: &mut PyNavigator,
    route: Vec<String>,
) -> PyResult<Vec<SignificanceBasedMetric>> {
    let mut hypotheses: Vec<SignificanceBasedMetric> = nav
        .nav
        .atoms()
        .filter(|a| a.starts_with("goal_achieved("))
        .map(|hyp| SignificanceBasedMetric {
            hypothesis: hyp,
            complete_facets: vec![],
            available_facets: vec![],
        })
        .collect();

    for hyp in hypotheses.iter_mut() {
        let hyp_route: Vec<String> = route
            .iter()
            .cloned()
            .chain([hyp.hypothesis.clone()])
            .collect();

        // Context: No facets activated for this hypothesis
        hyp.complete_facets = cache::facets(nav, &hyp_route, "facets by route failed")?;
        let total_facet_count = hyp.complete_facets.len() as f32;

        // Context: Observations / activated facets
        let mut current_hyp_route = route.clone();
        current_hyp_route.push(hyp.hypothesis.to_string());
        hyp.available_facets = cache::facets(nav, &current_hyp_route, "facets by route failed")?;
        let current_facet_count = hyp.available_facets.len() as f32;

        println!("Hypothesis: {:}", hyp.hypothesis);
        println!("Total number of facets: {:}", total_facet_count);
        println!(
            "Current number of facets (possibly reduced by observations): {:}",
            current_facet_count
        );

        if total_facet_count == 0.0 {
            println!("Ratio: {:.3}", 0);
        } else {
            println!("Ratio: {:.3}", current_facet_count / total_facet_count);
        }
    }

    Ok(hypotheses)
}

/*fn significance(
    nav: &mut PyNavigator,
    route: &[String],
    y: String,
    facet_inducing_atoms: &[String],
    re: Regex,
) -> Result<(f32, f32), String> {
    let mut ctx = route.to_vec();
    ctx.push(y.clone());

    let fc = count(&mut Weight::FacetCounting, &mut nav.nav, ctx.iter()).unwrap() as f32;

    if fc == 0.0 {
        if nav
            .nav
            .enumerate_solutions_quietly(Some(1), ctx.iter())
            .is_ok_and(|n| n < 1)
        {
            Err("no facets, no answer set".to_string())
        } else {
            Err("no facets, unique answer set".to_string())
        }
    } else {
        for a in facet_inducing_atoms.iter().filter(|f| re.is_match(f)) {
            let fc_a = unsafe {
                count(
                    &mut Weight::FacetCounting,
                    &mut nav.nav,
                    ctx.iter().chain([a.clone()].iter()),
                )
                .unwrap_unchecked() as f32
            };

            let fc_a_exc = unsafe {
                count(
                    &mut Weight::FacetCounting,
                    &mut nav.nav,
                    ctx.iter().chain([format!("~{a}")].iter()),
                )
                .unwrap_unchecked() as f32
            };

            let inc: f32 = 1.0 - (fc_a / fc);
            let exc: f32 = 1.0 - (fc_a_exc / fc);
        }

        Ok((inc, exc))
    }
}*/
