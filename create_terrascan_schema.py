from sqlalchemy import create_engine, MetaData, Table, Column, Integer, String, Float, Boolean, ForeignKey

# Replace with your actual password
engine = create_engine('postgresql://postgres:Mysql123@@localhost/terrascan')
metadata = MetaData()

# Taluks table
taluks = Table('taluks', metadata,
    Column('taluk_id', Integer, primary_key=True),
    Column('taluk_name', String),
    Column('district_name', String),
    Column('district_encoded', Integer),
    Column('taluk_encoded', Integer)
)

# Soil parameters table
soil_parameters = Table('soil_parameters', metadata,
    Column('taluk_id', Integer, ForeignKey('taluks.taluk_id'), primary_key=True),
    Column('ph', Float),
    Column('oc_percent', Float),
    Column('nitrogen', Float),
    Column('phosphorus', Float),
    Column('potassium', Float),
    # Add all soil and texture flags as Boolean
    Column('soil_red_loamy', Boolean),
    Column('soil_red_sandy_loam', Boolean),
    Column('soil_red_sandy', Boolean),
    Column('soil_red', Boolean),
    Column('soil_alluvial', Boolean),
    Column('soil_black', Boolean),
    Column('soil_lateritic_gravelly', Boolean),
    Column('soil_lateritic', Boolean),
    Column('soil_red_gravelly', Boolean),
    Column('texture_clay', Boolean),
    Column('texture_clay_loam', Boolean),
    Column('texture_coarse_sandy_loam', Boolean),
    Column('texture_fine_loamy', Boolean),
    Column('texture_lateritic', Boolean),
    Column('texture_light_clayey', Boolean),
    Column('texture_loamy', Boolean),
    Column('texture_loamy_sand', Boolean),
    Column('texture_red_clay_loam', Boolean),
    Column('texture_red_sandy_loam', Boolean),
    Column('texture_sandy', Boolean),
    Column('texture_sandy_clay', Boolean),
    Column('texture_sandy_clay_loam', Boolean),
    Column('texture_sandy_loam', Boolean)
)

# Soil images table
soil_images = Table('soil_images', metadata,
    Column('image_id', Integer, primary_key=True),
    Column('image_path', String),
    Column('soil_type', String),
    Column('taluk_id', Integer, ForeignKey('taluks.taluk_id'))
)

metadata.create_all(engine)
