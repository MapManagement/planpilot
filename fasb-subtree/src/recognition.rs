use std::collections::{HashMap, HashSet};

use pyo3::{PyResult, exceptions::PyRuntimeError, pyfunction};
use savan::nav::{
    facets::Facets,
    weights::{Weight, count},
};

use crate::wrappers::wrappers_bindings::PyNavigator;

#[pyfunction]
pub fn calculate_plan_based_metric(
    nav: &mut PyNavigator,
    route: Vec<String>,
    args: Vec<String>,
) -> PyResult<()> {
    // Key: hypothesis name; Value: number of plans for that hypothesis
    let mut hypotheses: HashMap<String, i32> = nav
        .nav
        .atoms()
        .filter(|a| a.starts_with("goal_achieved("))
        .map(|hyp| (hyp, 0))
        .collect();

    // Get all possible plans per hypothesis
    for (hyp, total_answer_set_count) in hypotheses.iter_mut() {
        let count = nav
            .nav
            .enumerate_solutions_quietly(None, [hyp.as_str()].into_iter())
            .map_err(|_| PyRuntimeError::new_err("enumerate_solutions_quietly failed"))?;
        *total_answer_set_count = count as i32;
    }

    // Compare total plan count and possible plans under current facets/observation per hypothesis
    for (hyp, total_answer_set_count) in hypotheses.iter_mut() {
        let count = nav
            .nav
            .enumerate_solutions_quietly(
                None,
                route
                    .iter()
                    .chain(args.iter())
                    .chain([hyp])
                    .map(String::as_str),
            )
            .map_err(|_| PyRuntimeError::new_err("enumerate_solutions_quietly failed"))?;
        let restricted_answer_set_count = count as i32;

        println!("Hypothesis: {:}", hyp);
        println!("Non-restrictive solutions: {:}", total_answer_set_count);
        println!("Current solutions: {:}", restricted_answer_set_count);

        if *total_answer_set_count != 0 {
            println!(
                "Ratio: {:.3}\n",
                restricted_answer_set_count as f64 / *total_answer_set_count as f64
            );
        } else {
            println!("Ratio: {:.3}\n", 0);
        }
    }

    Ok(())
}

#[pyfunction]
pub fn calculate_cautious_based_metric(nav: &mut PyNavigator, route: Vec<String>) -> PyResult<()> {
    // Key: hypothesis name; Value: all cautious consequences for that hypothesis
    let mut hypotheses_cautious: HashMap<String, Vec<String>> = nav
        .nav
        .atoms()
        .filter(|a| a.starts_with("goal_achieved("))
        .map(|hyp| (hyp, vec![]))
        .collect();

    // Get all cautious consequences per hypothesis
    for (hyp, cautious_consequences) in hypotheses_cautious.iter_mut() {
        let consequences = nav
            .nav
            .cautious_consequences([hyp.as_str()].into_iter())
            .ok_or(PyRuntimeError::new_err("cautious_consequences failed"))?;
        let names: Vec<String> = consequences.iter().map(|s| s.to_string()).collect();
        *cautious_consequences = names;
    }

    // Compare cautious consequences and cautious consequences hit by facets/observations per
    // hypothesis
    for (hyp, cautious_consequences) in hypotheses_cautious.iter_mut() {
        println!("Hypothesis: {:}", hyp);
        println!("Route: {:?}", route);

        let hash_cautious: HashSet<_> = cautious_consequences.iter().collect();
        let hash_observations: HashSet<_> = route.iter().collect();

        let overlap_count = hash_cautious.intersection(&hash_observations).count();

        println!(
            "Total number of cautious consequences: {:}",
            cautious_consequences.len()
        );
        println!(
            "Cautious consequences hit by observations: {:}",
            overlap_count
        );

        if !cautious_consequences.is_empty() {
            println!(
                "Ratio: {:.3}\n",
                overlap_count as f64 / cautious_consequences.len() as f64
            );
        } else {
            println!("Ratio: {:.3}\n", 0);
        }
    }

    Ok(())
}

#[pyfunction]
pub fn calculate_significance_based_metric(
    nav: &mut PyNavigator,
    route: Vec<String>,
) -> PyResult<()> {
    let hypotheses: Vec<String> = nav
        .nav
        .atoms()
        .filter(|a| a.starts_with("goal_achieved("))
        .collect();

    for hyp in hypotheses.iter() {
        let hyp_route: Vec<String> = route.iter().cloned().chain([hyp.clone()]).collect();

        // Context: No facets activated for this hypothesis
        let total_facet_count =
            count(&mut Weight::FacetCounting, &mut nav.nav, hyp_route.iter()).unwrap() as f32;

        // Context: Observations / activated facets
        let mut current_hyp_route = route.clone();
        current_hyp_route.push(hyp.to_string());
        let current_facet_count = count(
            &mut Weight::FacetCounting,
            &mut nav.nav,
            current_hyp_route.iter(),
        )
        .unwrap() as f32;

        println!("Hypothesis: {:}", hyp);
        println!("Total number of facets: {:}", total_facet_count);
        println!(
            "Current number of facets reduced by observations: {:}",
            current_facet_count
        );

        if total_facet_count == 0.0 {
            println!("Ratio: {:.3}", 0);
        } else {
            println!(
                "Ratio: {:.3}",
                current_facet_count as f32 / total_facet_count as f32
            );
        }
    }

    Ok(())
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
