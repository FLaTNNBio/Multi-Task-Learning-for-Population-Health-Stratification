# cate/models/causal_forest.R — multi_arm_causal_forest di grf, lanciato da cate/models/causal_forest.py.
#
# Riceve solo covariate, W, Y e cluster: gli effetti veri non arrivano mai a questo script.
# Uso: Rscript causal_forest.R <cartella di lavoro> <alberi causal> <alberi Y.hat> <seed> <processori>
#   legge    train.parquet (x_*, W_arm, Y, cluster), val.parquet (x_*), bracci.txt (il primo è il riferimento)
#   scrive   val_pred.parquet, oob_pred.parquet (Y_hat e un contrasto per braccio non di riferimento),
#            ate.csv, fasi.csv (tempo e picco di memoria per fase), versioni.csv

args <- commandArgs(trailingOnly = TRUE)
work <- args[1]
trees <- as.integer(args[2])
y_trees <- as.integer(args[3])
seed <- as.integer(args[4])
threads <- as.integer(args[5])
arms <- readLines(file.path(work, "bracci.txt"))

phases <- list()
phase_start <- Sys.time()

# Picco di memoria del processo R, compresa la parte C++ di grf che gc() non vede
peak_gb <- function() {
  cmd <- sprintf("$p = Get-Process -Id %d; \"$($p.PeakWorkingSet64) $($p.PeakPagedMemorySize64)\"", Sys.getpid())
  out <- system2("powershell", c("-NoProfile", "-Command", shQuote(cmd)), stdout = TRUE)
  as.numeric(strsplit(trimws(out[length(out)]), " ")[[1]]) / 1024^3
}

end_phase <- function(name) {
  sec <- as.numeric(difftime(Sys.time(), phase_start, units = "secs"))
  mem <- peak_gb()
  phases[[length(phases) + 1]] <<- data.frame(fase = name, secondi = sec, picco_ram_gb = mem[1], picco_impegnata_gb = mem[2])
  cat(sprintf("[%s] %s: %.1f s, picco RAM %.2f GB, impegnata %.2f GB\n", format(Sys.time(), "%H:%M:%S"), name, sec, mem[1], mem[2]))
  flush.console()
  phase_start <<- Sys.time()
}

train <- as.data.frame(arrow::read_parquet(file.path(work, "train.parquet")))
val <- as.data.frame(arrow::read_parquet(file.path(work, "val.parquet")))
x_cols <- grep("^x_", names(train), value = TRUE)
stopifnot(identical(x_cols, names(val)), setequal(unique(train$W_arm), arms))
X <- as.matrix(train[x_cols])
X_val <- as.matrix(val)
Y <- train$Y
W <- factor(train$W_arm, levels = arms)
clusters <- train$cluster
rm(train, val)
invisible(gc())
end_phase("lettura")

# Y.hat: serve anche sulla validation, quindi una regression forest propria invece di quella interna a grf.
# I cluster valgono anche qui: la previsione fuori campione deve escludere tutto lo scenario.
yf <- grf::regression_forest(X, Y, clusters = clusters, num.trees = y_trees, seed = seed, num.threads = threads)
Y_hat <- as.numeric(yf$predictions)
Y_hat_val <- predict(yf, X_val, num.threads = threads)$predictions
y_mb <- as.numeric(object.size(yf)) / 1024^2
rm(yf)
invisible(gc())
end_phase("foresta_Y_hat")

# Propensione nota: il trial è randomizzato a blocchi con probabilità 1/4
W_hat <- matrix(1 / length(arms), length(Y), length(arms), dimnames = list(NULL, arms))
f <- grf::multi_arm_causal_forest(X, Y, W, Y.hat = Y_hat, W.hat = W_hat, clusters = clusters, num.trees = trees, seed = seed,
                                  num.threads = threads, compute.oob.predictions = FALSE)
cf_mb <- as.numeric(object.size(f)) / 1024^2
end_phase("foresta_causal")

contrast_table <- function(p) {
  a <- p$predictions
  stopifnot(length(dim(a)) == 3, dim(a)[3] == 1)
  expected <- paste(arms[-1], "-", arms[1])
  stopifnot(identical(dimnames(a)[[2]], expected))
  m <- matrix(a[, , 1], nrow = dim(a)[1])
  colnames(m) <- paste0("contr_", arms[-1])
  m
}

val_out <- data.frame(Y_hat = Y_hat_val, contrast_table(predict(f, X_val, num.threads = threads)))
arrow::write_parquet(val_out, file.path(work, "val_pred.parquet"))
rm(val_out, X_val)
invisible(gc())
end_phase("previsione_val")

oob_out <- data.frame(Y_hat = Y_hat, contrast_table(predict(f, num.threads = threads)))
arrow::write_parquet(oob_out, file.path(work, "oob_pred.parquet"))
rm(oob_out)
invisible(gc())
end_phase("previsione_oob")

# Controllo: contrasti medi doppiamente robusti di grf, con errore standard per cluster
ate <- as.data.frame(grf::average_treatment_effect(f))
ate$contrasto <- rownames(ate)
write.csv(ate, file.path(work, "ate.csv"), row.names = FALSE)
end_phase("contrasti_medi")

write.csv(do.call(rbind, phases), file.path(work, "fasi.csv"), row.names = FALSE)
# multi_arm_causal_forest non si regola da sola: valgono i predefiniti, che si annotano così come sono
defaults <- formals(grf::multi_arm_causal_forest)
params <- sapply(c("sample.fraction", "mtry", "min.node.size", "honesty", "honesty.fraction", "honesty.prune.leaves", "alpha",
                   "imbalance.penalty", "stabilize.splits"), function(p) eval(defaults[[p]]))
write.csv(data.frame(
  r = as.character(getRversion()), grf = as.character(packageVersion("grf")), arrow = as.character(packageVersion("arrow")),
  y_forest_mb = y_mb, causal_forest_mb = cf_mb, parametri = paste(names(params), unlist(params), sep = "=", collapse = ";"),
  ci_group_size = f[["_ci_group_size"]]
), file.path(work, "versioni.csv"), row.names = FALSE)
cat("OK\n")
