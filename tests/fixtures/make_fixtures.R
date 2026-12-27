# Write the parity fixtures: outputs of R labNorm that tests/test_parity.py compares pylabnorm to.
#
# Usage: Rscript make_fixtures.R <labnorm_src> <r_data_dir>
#
# <r_data_dir> holds R's Clalit/ and UKBB/ reference data (see data-raw/export_from_r.R).
# Writes parity_normalize.csv.gz, parity_convert.csv.gz and parity_quantile_value.csv.gz next to this script.
# Units are written as "<NA>" for R's NA; expected values with 17 significant digits, "NA", or "ERROR" where R
# raises an error.

suppressPackageStartupMessages(library(data.table))

args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2)
pkgload::load_all(args[1], quiet = TRUE)
options(labNorm.dir = normalizePath(args[2]))
stopifnot(ln_data_downloaded())

out_dir <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))))

num17 <- function(x) ifelse(is.na(x), "NA", sprintf("%.17g", x))
unit_str <- function(u) ifelse(is.na(u), "<NA>", u)

references <- c("Clalit-demo", "Clalit", "UKBB")
ages <- c(19, 20, 21, 34, 35, 50.7, 79, 80, 81, 89, 90)
sexes <- c("male", "female")
quantiles <- c(0, 0.005, 0.01, 0.3, 0.5, 0.99, 1)

# the units a lab accepts: labs without default units also accept NA
lab_units <- function(lab) {
    info <- LAB_DETAILS[LAB_DETAILS$short_name == lab, ]
    units <- info$units[[1]]
    if (is.na(info$default_units) && !anyNA(units)) {
        units <- c(units, NA)
    }
    units
}

# the approxfun closures of a lab in a reference, without the groups that have no data
lab_funcs <- function(lab, reference) {
    funcs <- if (reference == "Clalit-demo") {
        LAB_QUANTILES[[lab]]
    } else {
        f <- file.path(getOption("labNorm.dir"), reference, paste0(LAB_TO_FILENAME[[lab]], ".rds"))
        if (file.exists(f)) readRDS(f) else NULL
    }
    funcs[vapply(funcs, is.function, logical(1))]
}

# values in the default units: below the smallest point, the 1st, 25th, 50th, 75th and 99th percentiles at
# age 50 (male, else female, else any group) and above the largest point
default_values <- function(lab, reference) {
    funcs <- lab_funcs(lab, reference)
    if (length(funcs) == 0) {
        return(c(-1, 0, 0.5, 1, 2, 10, 100))
    }
    all_x <- unlist(lapply(funcs, function(f) environment(f)$x))
    span <- diff(range(all_x))
    keys <- if (reference == "UKBB") c("[50,55).male", "[50,55).female") else c("50.male", "50.female")
    key <- c(intersect(keys, names(funcs)), names(funcs))[1]
    e <- environment(funcs[[key]])
    inside <- suppressWarnings(approxfun(e$y, e$x, rule = 2)(c(0.01, 0.25, 0.5, 0.75, 0.99)))
    c(min(all_x) - 0.1 * span - 1, inside, max(all_x) + 0.1 * span + 1)
}

# a value in the default units, expressed in `unit` (every conversion is linear)
in_unit <- function(values, lab, unit) {
    info <- LAB_DETAILS[LAB_DETAILS$short_name == lab, ]
    if (is.na(info$default_units) || unit == info$default_units) {
        return(values)
    }
    f <- UNITS_CONVERSION[[lab]][[which(info$units[[1]] == unit)]]
    (values - f(0)) / (f(1) - f(0))
}

normalize_rows <- list()
quantile_rows <- list()
for (reference in references) {
    for (lab in LAB_DETAILS$short_name) {
        base_values <- default_values(lab, reference)
        grid <- expand.grid(value_i = seq_along(base_values), age = ages, sex = sexes, stringsAsFactors = FALSE)
        for (unit in lab_units(lab)) {
            values <- in_unit(base_values, lab, unit)[grid$value_i]
            # an R error is recorded as "ERROR", which test_parity.py reports
            expected <- tryCatch(
                num17(suppressWarnings(suppressMessages(
                    ln_normalize(values, grid$age, grid$sex, lab, units = unit, reference = reference)
                ))),
                error = function(e) "ERROR"
            )
            normalize_rows[[length(normalize_rows) + 1]] <- data.table(
                reference = reference, lab = lab, units = unit_str(unit), age = grid$age, sex = grid$sex,
                value = num17(values), expected = expected
            )
        }
        qgrid <- expand.grid(quantile = quantiles, age = ages, sex = sexes, stringsAsFactors = FALSE)
        for (allow_edge in c(FALSE, TRUE)) {
            expected <- suppressWarnings(ln_patients_quantile_value(
                qgrid$quantile, qgrid$age, qgrid$sex, lab,
                reference = reference, allow_edge_quantiles = allow_edge
            ))
            quantile_rows[[length(quantile_rows) + 1]] <- data.table(
                reference = reference, lab = lab, age = qgrid$age, sex = qgrid$sex, quantile = qgrid$quantile,
                allow_edge = allow_edge, expected = num17(expected)
            )
        }
    }
}

convert_rows <- list()
for (lab in LAB_DETAILS$short_name) {
    for (unit in lab_units(lab)) {
        values <- c(0, 1, 7.5)
        expected <- tryCatch(
            num17(suppressMessages(ln_convert_units(values, unit, lab))),
            error = function(e) "ERROR"
        )
        convert_rows[[length(convert_rows) + 1]] <- data.table(
            lab = lab, units = unit_str(unit), value = num17(values), expected = expected
        )
    }
}

fwrite(rbindlist(normalize_rows), file.path(out_dir, "parity_normalize.csv.gz"))
fwrite(rbindlist(convert_rows), file.path(out_dir, "parity_convert.csv.gz"))
fwrite(rbindlist(quantile_rows), file.path(out_dir, "parity_quantile_value.csv.gz"))
