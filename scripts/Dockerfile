FROM debian:12.8

WORKDIR /app

RUN apt-get update && apt-get install -y curl bash gzip

RUN bash -c "bash <(curl -L micro.mamba.pm/install.sh)"
# ENV PATH="$PATH:$/root/micromamba/bin"

# COPY ./supp.tar.gz .
# RUN tar xf supp.tar.gz

# TODO Remove
# RUN mkdir xferbench/
# COPY env.yml .
# COPY xferbench/environment.yml .

# RUN micromamba env create -yf env.yml
# RUN micromamba env create -yf xferbench/environment.yml

# COPY ./supp.tar.gz .  # TODO Remove
