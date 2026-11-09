# cate/models/causal_forest.R — multi_arm_causal_forest di grf, lanciato da cate/models/causal_forest.py.
#
# Riceve solo covariate, W, Y e cluster: gli effetti veri non arrivano mai a questo script.
# Uso: Rscript causal_forest.R <cartella> <alberi causal> <alberi Y.hat> <seed> <processori> <alberi per gruppo causal> <alberi per gruppo Y.hat>
#   legge    train.parquet (x_*, W_arm, Y, cluster), val.parquet (x_*), bracci.txt (il primo è il riferimento)
#   scrive   val_pred.parquet, oob_pred.parquet (Y_hat e un contrasto per braccio non di riferimento),
#            ate.csv, fasi.csv (tempo e picco di memoria per fase), versioni.csv
#
# Addestramento a gruppi, per la RAM:
#   - foresta causal: ogni gruppo va su disco senza le covariate, poi merge_forests dà una foresta unica;
#   - foresta Y.hat: unirla non entrerebbe in memoria. Non serve: senza pesi la previsione di una regression forest è la media
#     delle foglie sugli alberi, quindi la media dei gruppi pesata per gli alberi è esattamente quella della foresta unita
#     (fuori campione il peso è il numero di alberi che non hanno visto la riga).

args <- commandArgs(trailingOnly = TRUE)
work <- args[1]
trees <- as.integer(args[2])
y_trees <- as.integer(args[3])
seed <- as.integer(args[4])
threads <- as.integer(args[5])
group <- as.integer(args[6])
y_group <- as.integer(args[7])
export_dir <- if (length(args) >= 8 && args[8] != "-") args[8] else NULL   # alberi su disco per il formato compatto di Python
export_only <- length(args) >= 9 && args[9] == "1"                         # dopo l'esportazione non serve unire e prevedere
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

# Divide il totale di alberi in gruppi; ogni gruppo ha un numero pari di alberi per ci.group.size = 2
group_sizes <- function(total, size) {
  stopifnot(total %% 2 == 0, size %% 2 == 0, size > 0)
  size <- min(size, total)
  c(rep(size, total %/% size), if (total %% size > 0) total %% size)
}

# Una riga per nodo e una per foglia con le statistiche di previsione: Python ricostruisce la foresta senza R
export_forest <- function(f, prefix) {
  pv <- unlist(f[["_pv_values"]], recursive = FALSE)
  lens <- lengths(pv)
  size <- unique(lens[lens > 0])
  stopifnot(length(size) == 1)
  n_nodes <- lengths(f[["_split_vars"]])
  nodes <- data.frame(
    tree = rep(seq_along(n_nodes) - 1L, n_nodes),
    left = as.integer(unlist(lapply(f[["_child_nodes"]], `[[`, 1))),
    right = as.integer(unlist(lapply(f[["_child_nodes"]], `[[`, 2))),
    var = as.integer(unlist(f[["_split_vars"]])),
    value = as.numeric(unlist(f[["_split_values"]])),
    pv_index = ifelse(lens > 0, cumsum(lens > 0) - 1L, -1L)
  )
  arrow::write_parquet(nodes, paste0(prefix, "_nodi.parquet"))
  arrow::write_parquet(as.data.frame(matrix(unlist(pv), ncol = size, byrow = TRUE)), paste0(prefix, "_foglie.parquet"))
  arrow::write_parquet(data.frame(root = as.integer(unlist(f[["_root_nodes"]])), n_nodes = as.integer(n_nodes)), paste0(prefix, "_radici.parquet"))
}

# grf inizializza ogni blocco di alberi con seed + indice del blocco: con semi vicini gruppi diversi ripeterebbero gli stessi
# campioni e la foresta avrebbe di fatto meno alberi. Il primo gruppo usa il seme dato, così un gruppo solo è la foresta unica.
group_seed <- function(g) seed + (g - 1L) * 1000000L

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
n <- length(Y)
val_sum <- numeric(nrow(X_val))
oob_sum <- numeric(n)
oob_count <- numeric(n)
y_mb <- 0
y_sizes <- group_sizes(y_trees, y_group)
for (g in seq_along(y_sizes)) {
  yf <- grf::regression_forest(X, Y, clusters = clusters, num.trees = y_sizes[g], seed = group_seed(g), num.threads = threads)
  val_sum <- val_sum + y_sizes[g] * predict(yf, X_val, num.threads = threads)$predictions
  out_of_bag <- y_sizes[g] - tabulate(unlist(yf[["_drawn_samples"]]) + 1L, nbins = n)
  ok <- out_of_bag > 0
  oob_sum[ok] <- oob_sum[ok] + out_of_bag[ok] * yf$predictions[ok]
  oob_count <- oob_count + out_of_bag
  y_mb <- max(y_mb, as.numeric(object.size(yf)) / 1024^2)
  if (!is.null(export_dir)) export_forest(yf, file.path(export_dir, sprintf("y_%03d", g)))
  rm(yf)
  invisible(gc())
  end_phase(sprintf("Y_hat_gruppo_%d", g))
}
Y_hat_val <- val_sum / y_trees
stopifnot(all(oob_count > 0))
Y_hat <- oob_sum / oob_count
rm(val_sum, oob_sum, oob_count)

# Propensione nota: il trial è randomizzato a blocchi con probabilità 1/4
W_hat <- matrix(1 / length(arms), n, length(arms), dimnames = list(NULL, arms))
sizes <- group_sizes(trees, group)
group_files <- file.path(work, sprintf("gruppo_%03d.rds", seq_along(sizes)))
template <- NULL
for (g in seq_along(sizes)) {
  f <- grf::multi_arm_causal_forest(X, Y, W, Y.hat = Y_hat, W.hat = W_hat, clusters = clusters, num.trees = sizes[g], seed = group_seed(g),
                                    num.threads = threads, compute.oob.predictions = FALSE)
  own <- startsWith(names(f), "_")
  if (!is.null(export_dir)) export_forest(f, file.path(export_dir, sprintf("causal_%03d", g)))
  if (is.null(template)) template <- unclass(f)[!own]   # covariate e parametri sono uguali in tutti i gruppi
  if (!export_only) saveRDS(unclass(f)[own], group_files[g], compress = FALSE)
  forest_class <- class(f)
  rm(f, own)
  invisible(gc())
  end_phase(sprintf("causal_gruppo_%d", g))
}
if (export_only) {
  write.csv(do.call(rbind, phases), file.path(work, "fasi.csv"), row.names = FALSE)
  cat("OK\n")
  quit(save = "no")
}

load_group <- function(path) structure(c(readRDS(path), template), class = forest_class)
if (length(sizes) == 1) {
  f <- load_group(group_files[1])
} else {
  f <- grf::merge_forests(lapply(group_files, load_group), compute.oob.predictions = FALSE)
}
unlink(group_files)
stopifnot(length(f[["_root_nodes"]]) == trees)
cf_mb <- as.numeric(object.size(f)) / 1024^2
invisible(gc())
end_phase("unione_causal")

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
  ci_group_size = f[["_ci_group_size"]], alberi_uniti = length(f[["_root_nodes"]])
), file.path(work, "versioni.csv"), row.names = FALSE)
cat("OK\n")
