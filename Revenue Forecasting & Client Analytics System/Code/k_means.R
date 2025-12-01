# install.packages(c("dplyr", "tidyr", "cluster", "ggplot2", "readr"))

library(dplyr)
library(tidyr)
library(cluster)
library(ggplot2)
library(readr)
file_path <- "E:/6080 CODE/Final_Dataset_6080.csv"

cat("📂 Loading dataset:", file_path, "...\n")

df <- readr::read_csv(file_path, locale = locale(encoding = "Latin1"), show_col_types = FALSE)

# 2️⃣ Correct column names (based on your output)
CLIENT_COL <- "Client_Name"
YEAR_COL   <- "Fiscal_Year"
VALUE_COL  <- "Amount Billed"

needed <- c(CLIENT_COL, YEAR_COL, VALUE_COL)
if (!all(needed %in% colnames(df))) {
  stop("❌ One or more columns not found. Check names: ", paste(needed, collapse = ", "))
}

# 3️⃣ Aggregate billed amount per client-year
agg <- df %>%
  group_by(.data[[CLIENT_COL]], .data[[YEAR_COL]]) %>%
  summarise(total_amt = sum(.data[[VALUE_COL]], na.rm = TRUE), .groups = "drop")

# 4️⃣ Pivot to wide (clients × years)
wide <- agg %>%
  tidyr::pivot_wider(
    names_from  = .data[[YEAR_COL]],
    values_from = total_amt,
    values_fill = 0
  )

client_names <- wide[[CLIENT_COL]]

X <- wide %>%
  select(-all_of(CLIENT_COL)) %>%
  as.matrix()

# 5️⃣ Scale
X_scaled <- scale(X)

# 6️⃣ Find best k using silhouette
ks <- 2:10
sil_values <- numeric(length(ks))

for (i in seq_along(ks)) {
  k <- ks[i]
  km <- kmeans(X_scaled, centers = k, nstart = 25)
  sil <- silhouette(km$cluster, dist(X_scaled))
  sil_values[i] <- mean(sil[, "sil_width"])
  cat(sprintf("k = %d, mean silhouette = %.4f\n", k, sil_values[i]))
}

best_k <- ks[which.max(sil_values)]
cat("\n🏆 Best k by silhouette =", best_k, "\n")

# 7️⃣ (Optional) Plot silhouette vs k
sil_df <- data.frame(k = ks, silhouette = sil_values)

ggplot(sil_df, aes(x = k, y = silhouette)) +
  geom_line() +
  geom_point() +
  ggtitle("Silhouette Score vs k") +
  theme_minimal()

# 8️⃣ Final K-means with best_k and save clusters
final_km <- kmeans(X_scaled, centers = best_k, nstart = 50)

clusters_df <- data.frame(
  Client_Name = client_names,
  cluster     = factor(final_km$cluster)
)

write.csv(clusters_df, "client_clusters_with_kmeans_R.csv", row.names = FALSE)
cat("💾 Saved clusters to 'client_clusters_with_kmeans_R.csv'\n")

# Final K-means with k = 2
final_km <- kmeans(X_scaled, centers = 2, nstart = 50)

# Add cluster labels to each client
clusters_df <- data.frame(
  Client_Name = client_names,
  cluster = factor(final_km$cluster)
)

# Save the clustered clients
write.csv(clusters_df, "client_clusters_with_kmeans_R.csv", row.names = FALSE)
cat("💾 Saved clusters to 'client_clusters_with_kmeans_R.csv'\n")

# Preview the first few rows
head(clusters_df)

library(dplyr)

df %>%
  inner_join(clusters_df, by = "Client_Name") %>%
  group_by(cluster) %>%
  summarise(
    avg_billed = mean(`Amount Billed`, na.rm = TRUE),
    total_billed = sum(`Amount Billed`, na.rm = TRUE),
    clients = n_distinct(Client_Name)
  )

