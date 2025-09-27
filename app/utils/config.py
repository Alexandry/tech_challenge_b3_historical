# src/config.py

# URI do MongoDB (usa root/rootpass definidos no docker-compose)
MONGO_URI = "mongodb://root:rootpass@localhost:27017/"

# Nome do banco
DB_NAME = "b3_database"

# Coleções
PRICES_COL = "ibovespa_historico"
MODELS_COL = "models"


# Pasta para salvar artefatos do modelo (.joblib)
ARTIFACTS_DIR = "models"

# Nome da coluna de preço que o modelo usa como base (troque se quiser)
# Pode ser "Fechamento" ou "Fech_Ajustado"
COL_CLOSE_FOR_MODEL = "Fech_Ajustado"
