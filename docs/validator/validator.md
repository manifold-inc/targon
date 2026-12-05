# Running a Validator

**Validator Prerequisites**

- Basic compute resources (any CPU server)
- Docker with the Compose plugin, `git` and `make`

## Validator Installation

**1. Clone the Repository**

```bash
git clone https://github.com/manifold-inc/targon.git
cd targon
```

**2. Environment Setup**

Create a `.env` file in the project directory and restrict it to your user,
since it holds your hotkey phrase:

```bash
cp deploy/.env.example .env
chmod 600 .env
```

```bash
### Required
HOTKEY_PHRASE="your hotkey phrase"
MONGO_USERNAME=
MONGO_PASSWORD=
VALIDATOR_IP="ipv4 address of the vali"

### Optional

# Sets a multiplier on all http connection timeouts
TIMEOUT_MULT=1

## Sends discord notifications for things like setting weights
# DISCORD_URL=

### Dev Variables (don't set unless needed)

## Netuid the validator is running on. Useful for testnet
# NETUID=4

## Chain to connect to
# CHAIN_ENDPOINT=wss://entrypoint-finney.opentensor.ai:443
```

> **Note:** Both Mongo environment keys are values **you define** and can be
> anything you want. We suggest using the output of
> `tr -dc A-Za-z0-9 </dev/urandom | head -c 24; echo` — run it twice, and use
> one result as the username and the other as the password. These **do not**
> need to be double-quoted in the `.env` file.

> **Note:** The compose file publishes Mongo on port 27017 on all interfaces,
> so these credentials are the only thing protecting it.

**3. Start the Validator**

```bash
make up-validator
```

This builds the images and starts the validator, the weights API and Mongo.

To stop the validator:

```bash
make down-validator
```

## Validator Monitoring and Maintenance

**Logs**

First, list the running containers:

```bash
docker compose --env-file .env -f deploy/docker-compose-validator.yml ps
```

Then view the logs of any service:

```bash
docker compose --env-file .env -f deploy/docker-compose-validator.yml logs -f validator
```

**Updates**

```bash
git pull
make up-validator
```