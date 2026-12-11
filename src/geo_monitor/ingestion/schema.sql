-- Metadatos espaciales y de catálogo de estaciones GNSS (UNR DataHoldings)
CREATE TABLE IF NOT EXISTS stations_meta (
    station_id      VARCHAR PRIMARY KEY,
    latitude        DOUBLE NOT NULL,
    longitude       DOUBLE NOT NULL,
    altitude_m      DOUBLE,
    network         VARCHAR,
    first_obs_date  DATE,
    last_obs_date   DATE,
    updated_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Series temporales diarias GNSS crudas (.tenv3 de UNR)
-- Nota: east_m, north_m, up_m almacenan la posición total (entero + fracción en metros)
CREATE TABLE IF NOT EXISTS gnss_raw (
    station_id      VARCHAR NOT NULL,
    obs_date        DATE NOT NULL,
    decimal_year    DOUBLE NOT NULL,
    east_m          DOUBLE NOT NULL,
    north_m         DOUBLE NOT NULL,
    up_m            DOUBLE NOT NULL,
    sigma_e_m       DOUBLE NOT NULL,
    sigma_n_m       DOUBLE NOT NULL,
    sigma_u_m       DOUBLE NOT NULL,
    ingested_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (station_id, obs_date)
);

-- Catálogo oficial de saltos / discontinuidades (steps.txt de UNR)
CREATE TABLE IF NOT EXISTS gnss_steps (
    station_id      VARCHAR NOT NULL,
    step_date       DATE NOT NULL,
    step_type       VARCHAR NOT NULL, -- 'equipment' (tipo 1) o 'earthquake' (tipo 2)
    event_code      VARCHAR NOT NULL, -- descripción de equipo o ID de evento USGS
    magnitude       DOUBLE,           -- solo poblado para tipo 'earthquake'
    distance_km     DOUBLE,           -- distancia al epicentro (solo 'earthquake')
    PRIMARY KEY (station_id, step_date, step_type, event_code)
);

-- Catálogo sísmico histórico (API FDSN de USGS)
CREATE TABLE IF NOT EXISTS earthquakes (
    event_id        VARCHAR PRIMARY KEY,
    time_utc        TIMESTAMP NOT NULL,
    latitude        DOUBLE NOT NULL,
    longitude       DOUBLE NOT NULL,
    depth_km        DOUBLE,
    magnitude       DOUBLE NOT NULL,
    mag_type        VARCHAR,
    place           VARCHAR,
    ingested_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);