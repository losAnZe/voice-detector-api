import os
from fastapi import HTTPException, Security, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from typing import Optional

# Define the security scheme
security = HTTPBearer()

def verify_api_key(credentials: HTTPAuthorizationCredentials = Security(security)):
    """
    Verifies the API key provided in the Authorization header.
    Expects header: "Authorization: Bearer <API_KEY>"
    
    Returns True if valid, raises HTTPException otherwise.
    """
    api_key = os.environ.get("API_KEY")
    
    if not api_key:
        # If API_KEY is not set on server, we might want to fail open or closed. 
        # For security, failing closed (500) or handling it is better, but here we assume it must be set.
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Server misconfiguration: API_KEY not set"
        )
        
    if not credentials:
         raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing authentication credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if credentials.credentials != api_key:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid API Key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    return True
