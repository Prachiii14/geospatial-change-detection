-- GIS Change Detection: database schema (PostgreSQL / pgAdmin)
CREATE TABLE IF NOT EXISTS change_master (
    id SERIAL PRIMARY KEY,
    run_id TEXT NOT NULL UNIQUE,
    ulb TEXT NOT NULL,
    ward TEXT NOT NULL,
    image_type TEXT NOT NULL CHECK (image_type IN ('satellite', 'drone')),
    before_year INTEGER,
    after_year INTEGER,
    media_folder TEXT NOT NULL,
    pixel_size_m REAL,
    demolished_count INTEGER,
    demolished_area_m2 REAL,
    new_building_count INTEGER,
    new_building_area_m2 REAL,
    similar_percent REAL,
    comparison_path TEXT,
    overlay_path TEXT,
    difference_path TEXT,
    top_changes_path TEXT,
    geojson_path TEXT,
    shapefile_path TEXT,
    shapefile_zip_path TEXT,
    class_raster_path TEXT,
    report_path TEXT,
    warnings JSONB,
    notes JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS change_part (
    id SERIAL PRIMARY KEY,
    master_id INTEGER NOT NULL REFERENCES change_master(id) ON DELETE CASCADE,
    part_no INTEGER NOT NULL,
    no_data BOOLEAN NOT NULL DEFAULT FALSE,
    demolished_count INTEGER,
    demolished_area_m2 REAL,
    new_building_count INTEGER,
    new_building_area_m2 REAL,
    similar_percent REAL,
    comparison_path TEXT,
    shapefile_path TEXT,
    shapefile_zip_path TEXT,
    UNIQUE (master_id, part_no)
);

CREATE INDEX IF NOT EXISTS idx_change_master_lookup ON change_master (ulb, ward, image_type);

-- Additive table: leaves existing run/part tables untouched. Polygon IDs are unique per run.
CREATE TABLE IF NOT EXISTS building_property (
    id BIGSERIAL PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES change_master(run_id) ON DELETE CASCADE,
    polygon_id INTEGER NOT NULL,
    owner_name TEXT NOT NULL,
    property_number TEXT NOT NULL,
    change_type TEXT,
    area_m2 REAL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (run_id, polygon_id)
);
CREATE INDEX IF NOT EXISTS idx_building_property_run ON building_property (run_id, polygon_id);

-- Every polygon a comparison creates (same ID as the shapefile "ID" field / changes.geojson "id").
-- Filled automatically when a run is saved; building_property rows point at these.
CREATE TABLE IF NOT EXISTS building_polygon (
    id BIGSERIAL PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES change_master(run_id) ON DELETE CASCADE,
    polygon_id INTEGER NOT NULL,
    change_type TEXT NOT NULL CHECK (change_type IN ('demolished', 'new_building')),
    area_m2 REAL,
    confidence REAL,
    part_no INTEGER,
    geometry JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (run_id, polygon_id)
);
CREATE INDEX IF NOT EXISTS idx_building_polygon_run ON building_polygon (run_id, change_type);

-- A property can only be mapped to a polygon that exists in the same run.
-- NOT VALID: rows saved before this table existed are not re-checked (they are back-filled when their run is opened).
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'fk_property_polygon') THEN
        ALTER TABLE building_property
            ADD CONSTRAINT fk_property_polygon FOREIGN KEY (run_id, polygon_id)
            REFERENCES building_polygon (run_id, polygon_id) ON DELETE CASCADE NOT VALID;
    END IF;
END $$;