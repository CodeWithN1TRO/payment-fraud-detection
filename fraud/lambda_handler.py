"""AWS Lambda Function URL adapter. The first request initializes the cached scorer."""

from mangum import Mangum

from .api import app

handler = Mangum(app, lifespan="off")
