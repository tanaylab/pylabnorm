# Export the data of the R package labNorm to plain files that data-raw/build_data.py turns into
# the Python package's data.
#
# Usage: Rscript export_from_r.R <labnorm_src> <out_dir> [<r_data_dir>]
#
# <r_data_dir> (default <out_dir>/r-data) holds R's Clalit/ and UKBB/ reference data; it is downloaded with
# ln_download_data if missing. The references are read with labNorm's load_quantiles(), so the export holds
# what R normalizes with (e.g. without the negative values that it drops from the Clalit data).
#
# Writes into <out_dir>:
#   labs.json                    one object per LAB_DETAILS row
#   examples/hemoglobin_data.csv, examples/creatinine_data.csv
#   csv/<Reference>/<file>.csv.gz  columns group,value,quantile for Clalit, UKBB and Clalit-demo
#
# Numbers are written with 17 significant digits so they parse back to the same doubles.

suppressPackageStartupMessages({
    library(jsonlite)
    library(data.table)
})

args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) %in% 2:3)
labnorm_src <- args[1]
out_dir <- args[2]
r_data <- if (length(args) == 3) args[3] else file.path(out_dir, "r-data")

pkgload::load_all(labnorm_src, quiet = TRUE)

dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
if (!all(file.exists(file.path(r_data, c("Clalit", "UKBB"), "WBC.rds")))) {
    dir.create(r_data, recursive = TRUE, showWarnings = FALSE)
    ln_download_data(dir = r_data)
}

num17 <- function(x) sprintf("%.17g", x)

# lab metadata
# every conversion formula is linear, so it is stored as (multiplier, offset)
linear_conversion <- function(f) {
    offset <- f(0)
    multiplier <- f(1) - f(0)
    stopifnot(abs(f(2) - (offset + 2 * multiplier)) < 1e-12)
    c(multiplier, offset)
}

na_null <- function(x) if (is.na(x)) NULL else x

labs <- lapply(seq_len(nrow(LAB_DETAILS)), function(i) {
    row <- LAB_DETAILS[i, ]
    lab <- row$short_name
    units <- row$units[[1]]
    res <- list(
        short_name = lab,
        long_name = row$long_name,
        units = as.list(units),
        default_units = na_null(row$default_units),
        low_male = na_null(row$low_male),
        high_male = na_null(row$high_male),
        low_female = na_null(row$low_female),
        high_female = na_null(row$high_female),
        clalit_code = na_null(row$clalit_code),
        ukbb_code = na_null(row$ukbb_code),
        ukbb_units = na_null(row$ukbb_units),
        file = unname(LAB_TO_FILENAME[[lab]])
    )
    if (!is.na(row$default_units)) {
        conversion <- UNITS_CONVERSION[[lab]]
        stopifnot(identical(names(conversion), units))
        # [unit, multiplier, offset] triples: jsonlite cannot write an empty ("") object key
        # (by position: R cannot look up the unit "" by name)
        res$conversions <- lapply(seq_along(units), function(j) c(list(units[j]), as.list(linear_conversion(conversion[[j]]))))
    }
    res
})
writeLines(
    toJSON(labs, auto_unbox = TRUE, digits = I(17), null = "null", na = "null", pretty = TRUE),
    file.path(out_dir, "labs.json")
)

# example datasets
dir.create(file.path(out_dir, "examples"), showWarnings = FALSE)
for (name in c("hemoglobin_data", "creatinine_data")) {
    df <- get(name)
    fwrite(
        data.table(age = num17(df$age), sex = df$sex, value = num17(df$value)),
        file.path(out_dir, "examples", paste0(name, ".csv"))
    )
}

# reference distributions: the interpolation points of every approxfun(rule = 2) closure
closure_points <- function(f) {
    e <- environment(f)
    stopifnot(e$method == 1, e$f == 0, e$yleft == e$y[1], e$yright == e$y[length(e$y)], !is.unsorted(e$x, strictly = TRUE))
    list(value = e$x, quantile = e$y)
}

write_reference <- function(funcs_by_file, reference) {
    dir <- file.path(out_dir, "csv", reference)
    dir.create(dir, recursive = TRUE, showWarnings = FALSE)
    for (file in names(funcs_by_file)) {
        funcs <- funcs_by_file[[file]]
        # groups without data are NA in R
        funcs <- funcs[vapply(funcs, is.function, logical(1))]
        pts <- lapply(funcs, closure_points)
        dt <- data.table(
            group = rep(names(pts), vapply(pts, function(p) length(p$value), integer(1))),
            value = num17(unlist(lapply(pts, `[[`, "value"), use.names = FALSE)),
            quantile = num17(unlist(lapply(pts, `[[`, "quantile"), use.names = FALSE))
        )
        fwrite(dt, file.path(dir, paste0(file, ".csv.gz")))
    }
    message(reference, ": ", length(funcs_by_file), " labs")
}

options(labNorm.dir = normalizePath(r_data))
for (reference in c("Clalit", "UKBB")) {
    files <- sub("\\.rds$", "", list.files(file.path(r_data, reference), pattern = "\\.rds$"))
    labs <- LAB_DETAILS$short_name[LAB_TO_FILENAME[LAB_DETAILS$short_name] %in% files]
    stopifnot(length(files) > 0, setequal(LAB_TO_FILENAME[labs], files))
    funcs_by_file <- setNames(lapply(labs, function(lab) load_quantiles(reference, lab)), LAB_TO_FILENAME[labs])
    write_reference(funcs_by_file, reference)
}

demo <- LAB_QUANTILES
names(demo) <- unname(LAB_TO_FILENAME[names(demo)])
stopifnot(!anyNA(names(demo)), !anyDuplicated(names(demo)))
write_reference(demo, "Clalit-demo")
