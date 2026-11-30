#!/usr/bin/env Rscript

suppressPackageStartupMessages({
    library(data.table)
    library(susieR)
})

args <- commandArgs(
    trailingOnly = TRUE
)

get_arg <- function(name, default = NULL) {
    i <- match(name, args)

    if (is.na(i)) {
        return(default)
    }

    if (i == length(args)) {
        stop("Missing value for ", name)
    }

    args[[i + 1]]
}


GWAS_FILE <- get_arg("--gwas")
LD_DIR    <- get_arg("--ld-dir")
OUT       <- get_arg("--out")

N_REF <- as.numeric(
    get_arg(
        "--n-ref",
        NA_character_
    )
)

GWS_P <- as.numeric(
    get_arg(
        "--gws-p",
        "5e-8"
    )
)

L_MAX <- as.integer(
    get_arg(
        "--L",
        "10"
    )
)

COVERAGE <- as.numeric(
    get_arg(
        "--coverage",
        "0.95"
    )
)

MIN_ABS_CORR <- as.numeric(
    get_arg(
        "--min-abs-corr",
        "0.5"
    )
)

MAX_ITER <- as.integer(
    get_arg(
        "--max-iter",
        "1000"
    )
)


if (
    is.null(GWAS_FILE)
    ||
    is.null(LD_DIR)
    ||
    is.null(OUT)
) {
    stop(
        "Required: --gwas --ld-dir --n-ref --out"
    )
}


# Require the actual size of the external LD reference panel.
if (
    length(N_REF) != 1L ||
    !is.finite(N_REF) ||
    N_REF < 2 ||
    N_REF != floor(N_REF)
) {
    stop("--n-ref must be an integer LD reference sample size >= 2.",
         call. = FALSE)
}

# Do not silently fall back to a model without finite-LD correction.
formals_rss <- names(formals(susieR::susie_rss))
if (!("R_finite" %in% formals_rss)) {
    stop(
        "Installed susieR ", as.character(packageVersion("susieR")),
        " does not support R_finite. Install a compatible susieR version ",
        "before running LCSR. Finite-LD correction is required.",
        call. = FALSE
    )
}


dir.create(
    OUT,
    recursive = TRUE,
    showWarnings = FALSE
)


GWS_Z <- qnorm(
    1 - GWS_P / 2
)


gwas <- fread(
    GWAS_FILE
)


required <- c(
    "SNP",
    "Z",
    "N",
    "LD_BLOCK"
)


if (!all(
    required %in% names(gwas)
)) {
    stop(
        "GWAS missing required columns"
    )
}


gwas <- gwas[
    is.finite(Z)
    &
    is.finite(N)
    &
    N > 0
]


selected <- unique(
    gwas[
        abs(Z) >= GWS_Z,
        LD_BLOCK
    ]
)


cat(
    "============================================\n",
    "LCSR SuSiE-RSS\n",
    "============================================\n",
    sep = ""
)

cat(
    "GWS P       =", GWS_P, "\n",
    "GWS |Z|     =", GWS_Z, "\n",
    "Selected blocks =", length(selected), "\n",
    "L_MAX       =", L_MAX, "\n",
    "Coverage    =", COVERAGE, "\n",
    "susieR version =", as.character(packageVersion("susieR")), "\n",
    "R_finite required = TRUE\n",
    "R_finite    =", N_REF, "\n"
)


signal_mass <- list()
signal_snp <- list()
failed <- list()

signal_counter <- 0L


for (
    block in selected
) {
    cat(
        "\nBLOCK=",
        block,
        "\n"
    )

    meta_file <- file.path(
        LD_DIR,
        paste0(
            block,
            ".snps.tsv"
        )
    )

    ld_file <- file.path(
        LD_DIR,
        paste0(
            block,
            ".ld.tsv.gz"
        )
    )


    if (
        !file.exists(meta_file)
        ||
        !file.exists(ld_file)
    ) {
        failed[[length(failed) + 1L]] <- data.table(
            LD_BLOCK = block,
            reason = "MISSING_LD_RESOURCE"
        )

        next
    }


    meta <- fread(
        meta_file
    )

    if (
        !"SNP" %in% names(meta)
    ) {
        names(meta)[1] <- "SNP"
    }


    R <- as.matrix(
        fread(
            ld_file,
            header = FALSE
        )
    )


    if (
        nrow(R) != nrow(meta)
        ||
        ncol(R) != nrow(meta)
    ) {
        failed[[length(failed) + 1L]] <- data.table(
            LD_BLOCK = block,
            reason = "LD_DIMENSION_MISMATCH"
        )

        next
    }


    z <- gwas[
        LD_BLOCK == block
    ]


    idx <- match(
        meta$SNP,
        z$SNP
    )

    keep <- which(
        !is.na(idx)
    )


    if (
        length(keep) < 2
    ) {
        failed[[length(failed) + 1L]] <- data.table(
            LD_BLOCK = block,
            reason = "LT2_COMMON_SNP"
        )

        next
    }


    meta2 <- meta[
        keep
    ]

    zz <- z[
        idx[
            keep
        ]
    ]


    Rsub <- R[
        keep,
        keep,
        drop = FALSE
    ]


    Rsub <- (
        Rsub
        +
        t(Rsub)
    ) / 2

    diag(Rsub) <- 1


    zvec <- zz$Z


    n_gwas <- round(
        median(
            zz$N,
            na.rm = TRUE
        )
    )


    L_use <- min(
        L_MAX,
        length(zvec)
    )


    call_args <- list(
        z = zvec,
        R = Rsub,
        n = n_gwas,
        L = L_use,
        estimate_residual_variance = FALSE,
        R_finite = N_REF,
        max_iter = MAX_ITER,
        verbose = FALSE
    )


    if (
        "convergence_method"
        %in%
        formals_rss
    ) {
        call_args$convergence_method <- "pip"
    }


    fit <- tryCatch(
        do.call(
            susieR::susie_rss,
            call_args
        ),
        error = function(e) {
            failed[[length(failed) + 1L]] <<- data.table(
                LD_BLOCK = block,
                reason = paste0(
                    "SUSIE_ERROR:",
                    conditionMessage(e)
                )
            )

            NULL
        }
    )


    if (
        is.null(fit)
    ) {
        next
    }


    cs <- susie_get_cs(
        fit,
        Xcorr = Rsub,
        coverage = COVERAGE,
        min_abs_corr = MIN_ABS_CORR,
        dedup = TRUE
    )


    if (
        is.null(cs$cs)
        ||
        length(cs$cs) == 0
    ) {
        next
    }


    cs_names <- names(
        cs$cs
    )


    for (
        j in seq_along(
            cs$cs
        )
    ) {
        cs_idx <- cs$cs[[j]]

        if (
            length(cs_idx) == 0
        ) {
            next
        }


        comp <- suppressWarnings(
            as.integer(
                gsub(
                    "[^0-9]",
                    "",
                    cs_names[j]
                )
            )
        )


        if (
            !is.finite(comp)
            ||
            comp < 1
            ||
            comp > nrow(fit$alpha)
        ) {
            comp <- j
        }


        alpha <- fit$alpha[
            comp,
        ]


        alpha[
            !is.finite(alpha)
            |
            alpha < 0
        ] <- 0


        if (
            sum(alpha) <= 0
        ) {
            next
        }


        alpha <- alpha /
            sum(alpha)


        anchor_local <- cs_idx[
            which.max(
                abs(
                    zvec[
                        cs_idx
                    ]
                )
            )
        ]


        anchor_snp <- meta2$SNP[
            anchor_local
        ]

        anchor_z <- zvec[
            anchor_local
        ]


        H <- anchor_z^2


        signal_counter <-
            signal_counter + 1L


        signal_id <- paste0(
            "S",
            signal_counter
        )


        signal_mass[[
            length(signal_mass) + 1L
        ]] <- data.table(

            locus = block,

            signal_id = signal_id,

            susie_component = comp,

            anchor_SNP = anchor_snp,

            anchor_Z = anchor_z,

            H_signal = H,

            median_N = n_gwas,

            susie_converged =
                isTRUE(
                    fit$converged
                )
        )


        signal_snp[[
            length(signal_snp) + 1L
        ]] <- data.table(

            locus = block,

            signal_id = signal_id,

            SNP = meta2$SNP,

            P_SNP_GIVEN_SIGNAL = alpha,

            in_CS95 =
                seq_along(alpha)
                %in%
                cs_idx
        )
    }
}


mass_dt <- if (
    length(signal_mass)
) {
    rbindlist(
        signal_mass
    )
} else {
    data.table(
        locus = character(),
        signal_id = character(),
        susie_component = integer(),
        anchor_SNP = character(),
        anchor_Z = numeric(),
        H_signal = numeric(),
        median_N = numeric(),
        susie_converged = logical()
    )
}


snp_dt <- if (
    length(signal_snp)
) {
    rbindlist(
        signal_snp
    )
} else {
    data.table(
        locus = character(),
        signal_id = character(),
        SNP = character(),
        P_SNP_GIVEN_SIGNAL = numeric(),
        in_CS95 = logical()
    )
}


failed_dt <- if (
    length(failed)
) {
    rbindlist(
        failed
    )
} else {
    data.table(
        LD_BLOCK = character(),
        reason = character()
    )
}


fwrite(
    mass_dt,
    file.path(
        OUT,
        "signal_mass.tsv"
    ),
    sep = "\t"
)


fwrite(
    snp_dt,
    file.path(
        OUT,
        "signals.tsv.gz"
    ),
    sep = "\t"
)


fwrite(
    failed_dt,
    file.path(
        OUT,
        "susie_failed.tsv"
    ),
    sep = "\t"
)


cat(
    "\nIndependent signals =",
    nrow(mass_dt),
    "\n"
)

cat(
    "Failed blocks =",
    nrow(failed_dt),
    "\n"
)

cat(
    "SUSIE_GATE=PASS\n"
)
