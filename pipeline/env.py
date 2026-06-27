import yaml
environment_data = {
    "name": "pipeline_unified",
    "channels": [
        "rosettacommons", 
        "pytorch",         
        "nvidia",         
        "conda-forge",    
        "defaults"         
    ],
    "dependencies": [
        "python=3.10",
        
        "pyrosetta",     
        "rdkit",          
        "openbabel",      
        
        "pandas",         
        "numpy",          
        "scipy",           
        "tqdm",            
        "pydantic",        

        "pip",
        {
            "pip": [
                "meeko"   
            ]
        }
    ]
}

with open("environment.yml", "w", encoding="utf-8") as yaml_file:
    yaml.dump(environment_data, yaml_file, default_flow_style=False, sort_keys=False)

print("Yaml file generated")